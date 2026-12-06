"""OpenAI Responses API adapter.

Verified on GPT-5.6 Luna (luna-v0.1 and the luna-check runs): function tools,
`reasoning.effort`, `max_output_tokens`, `prompt_cache_key` (cache shared across runs
with the same key and prefix), and usage `input_tokens_details.cached_tokens` and
`output_tokens_details.reasoning_tokens`. Terra uses the same API but is UNVERIFIED.
`tests/test_openai_live.py` re-checks it with a real key.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx

from tokenos.config import get_settings
from tokenos.models import LLMRequest, LLMResponse, ToolCall, Usage
from tokenos.tools.registry import tool_wire_format


class OpenAIResponsesAdapter:
    def __init__(self, model: str) -> None:
        self.name = model
        s = get_settings()
        if not s.openai_api_key:
            raise RuntimeError("TOKENOS_OPENAI_API_KEY is not set")
        self._url = s.openai_base_url.rstrip("/") + "/responses"
        self._headers = {"Authorization": f"Bearer {s.openai_api_key}"}
        self._timeout = s.llm_timeout_s

    @staticmethod
    def build_body(req: LLMRequest) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for m in req.messages:
            if m.kind == "user":
                items.append({"role": "user", "content": m.content})
            elif m.kind == "assistant":
                items.append({"role": "assistant", "content": m.content})
            elif m.kind == "tool_call" and m.tool_call:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": m.tool_call.call_id,
                        "name": m.tool_call.name,
                        "arguments": json.dumps(m.tool_call.arguments),
                    }
                )
            elif m.kind == "tool_result":
                items.append({"type": "function_call_output", "call_id": m.call_id, "output": m.content})
        body: dict[str, Any] = {
            "model": req.model,
            "instructions": req.system,
            "input": items,
            "reasoning": {"effort": req.effort},
            "max_output_tokens": req.max_output_tokens,
            "store": False,
        }
        if req.tools:  # a plain conversation sends no tools at all
            body["tools"] = [tool_wire_format(t) for t in req.tools]
        if req.cache_key:
            body["prompt_cache_key"] = req.cache_key
        return body

    @staticmethod
    def parse(data: dict[str, Any]) -> LLMResponse:
        text, calls = "", []
        for item in data.get("output", []):
            if item.get("type") == "function_call":
                try:
                    args = json.loads(item.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                calls.append(ToolCall(call_id=item.get("call_id", ""), name=item["name"], arguments=args))
            elif item.get("type") == "message":
                for c in item.get("content", []):
                    if c.get("type") == "output_text":
                        text += c.get("text", "")
        u = data.get("usage") or {}
        usage = Usage(
            input_tokens=u.get("input_tokens", 0),
            cached_input_tokens=(u.get("input_tokens_details") or {}).get("cached_tokens", 0),
            output_tokens=u.get("output_tokens", 0),
            reasoning_tokens=(u.get("output_tokens_details") or {}).get("reasoning_tokens", 0),
        )
        return LLMResponse(
            text=text,
            tool_calls=calls,
            usage=usage,
            incomplete=data.get("status") == "incomplete",
            raw={"id": data.get("id")},
        )

    async def generate(self, request: LLMRequest) -> LLMResponse:
        body = self.build_body(request)
        delay = 1.0
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            for attempt in range(4):
                r = await client.post(self._url, headers=self._headers, json=body)
                if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                    await asyncio.sleep(delay)
                    delay *= 2
                    continue
                r.raise_for_status()
                return self.parse(r.json())
        raise RuntimeError("unreachable")
