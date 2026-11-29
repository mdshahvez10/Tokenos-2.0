"""Deterministic mock LLM for tests, CI and offline development.

It behaves like a careful tool-calling model on the commerce tasks:
- it reads only the request (task text, tool list, transcript), never task metadata;
- it can only call tools that were actually exposed to it;
- it can only use facts visible in its context (compacted or externalized
  results are re-fetched, just as a real agent would);
- it reports usage like a provider, including a simulated prefix cache
  (>=1024-token prefixes, 128-token granularity) and effort-dependent reasoning tokens.

The mock is a harness, not a result: report research numbers only from real models.
"""

from __future__ import annotations

import json
import re
from typing import Any

from tokenos.models import LLMRequest, LLMResponse, ToolCall, Usage
from tokenos.tokens import CHARS_PER_TOKEN, count_json, count_text
from tokenos.tools.registry import tool_wire_format

EMAIL = r"[\w.+-]+@[\w-]+\.[a-z]+"
INTENTS: list[tuple[str, re.Pattern[str]]] = [
    ("refund_recent", re.compile(rf"Refund the most recent delivered order for ({EMAIL})")),
    ("refund_oldest", re.compile(rf"Refund the oldest delivered order for ({EMAIL})")),
    ("cancel", re.compile(r"Cancel the latest pending order for (.+?)\.$")),
    ("address", re.compile(r"Change the shipping address on (.+?)'s processing order to (.+?), (.+?), (\d+)\.")),
    ("coupon", re.compile(rf"Apply coupon (\w+) to the pending order of ({EMAIL})")),
    ("reserve", re.compile(rf"Reserve (\d+) units of the (.+?) for ({EMAIL})")),
    ("create", re.compile(rf"Place an order for (\d+) (.+?) for ({EMAIL})")),
]
REASONING_BASE = {"low": 60, "medium": 240, "high": 700}


class _Final(Exception):
    def __init__(self, text: str) -> None:
        self.text = text


class MockLLM:
    name = "mock"
    _prefix_cache: dict[str, str] = {}

    async def generate(self, request: LLMRequest) -> LLMResponse:
        serialized = self._serialize(request)
        input_tokens = count_text(serialized)
        cached = self._cached_tokens(request.cache_key, serialized)

        obs = self._observations(request)
        try:
            call = self._next_call(request, obs)
            answer_tokens = count_json({"name": call.name, "arguments": call.arguments}) + 10
            text = ""
            calls = [call]
        except _Final as f:
            text, calls = f.text, []
            answer_tokens = count_text(text) + 5

        reasoning = REASONING_BASE[request.effort] + 15 * len(obs)
        if reasoning + answer_tokens > request.max_output_tokens:
            return LLMResponse(
                incomplete=True,
                usage=Usage(
                    input_tokens=input_tokens,
                    cached_input_tokens=cached,
                    output_tokens=request.max_output_tokens,
                    reasoning_tokens=min(reasoning, request.max_output_tokens),
                ),
            )
        return LLMResponse(
            text=text,
            tool_calls=calls,
            usage=Usage(
                input_tokens=input_tokens,
                cached_input_tokens=cached,
                output_tokens=reasoning + answer_tokens,
                reasoning_tokens=reasoning,
            ),
        )

    # ------------------------------------------------------------- provider sim
    @staticmethod
    def _serialize(req: LLMRequest) -> str:
        parts = [req.system, json.dumps([tool_wire_format(t) for t in req.tools], separators=(",", ":"))]
        for m in req.messages:
            if m.kind == "tool_call" and m.tool_call:
                parts.append(json.dumps({"call": m.tool_call.name, "args": m.tool_call.arguments}))
            else:
                parts.append(m.content)
        return "\n".join(parts)

    def _cached_tokens(self, key: str | None, serialized: str) -> int:
        if not key:
            return 0
        if len(self._prefix_cache) > 5000:  # bound memory in long-lived workers
            self._prefix_cache.clear()
        prev = self._prefix_cache.get(key, "")
        self._prefix_cache[key] = serialized
        common = 0
        for a, b in zip(prev, serialized, strict=False):
            if a != b:
                break
            common += 1
        tokens = int(common / CHARS_PER_TOKEN)
        return (tokens // 128) * 128 if tokens >= 1024 else 0

    # ---------------------------------------------------------------- "policy"
    @staticmethod
    def _observations(req: LLMRequest) -> list[tuple[str, dict[str, Any]]]:
        pending: dict[str, str] = {}
        out: list[tuple[str, dict[str, Any]]] = []
        for m in req.messages:
            if m.kind == "tool_call" and m.tool_call:
                pending[m.tool_call.call_id] = m.tool_call.name
            elif m.kind == "tool_result" and m.call_id in pending:
                try:
                    payload = json.loads(m.content)
                except json.JSONDecodeError:
                    payload = {}
                out.append((pending[m.call_id], payload))
        return out

    def _next_call(self, req: LLMRequest, obs: list[tuple[str, dict[str, Any]]]) -> ToolCall:
        task = req.messages[0].content
        available = {t.name for t in req.tools}
        step = len(obs)

        def latest(name: str) -> dict[str, Any] | None:
            for n, payload in reversed(obs):
                if n == name and "_externalized" not in payload:
                    return payload
            return None

        for _, payload in obs[-1:]:
            if "error" in payload:
                raise _Final(f"The task failed: {payload['error']}")

        def need(name: str, **args: Any) -> ToolCall:
            if name not in available:
                raise _Final(f"I cannot complete this task: no tool available to run {name}.")
            return ToolCall(call_id=f"call_{step}", name=name, arguments=args)

        def customer(query: str) -> str:
            res = latest("find_customer")
            if res is None:
                raise _Need(need("find_customer", query=query))
            matches = res.get("matches") or []
            if not matches or "customer_id" not in matches[0]:
                raise _Final(f"No customer found for {query}.")
            return matches[0]["customer_id"]

        def orders(cid: str) -> list[dict[str, Any]]:
            res = latest("list_orders")
            if res is None:
                raise _Need(need("list_orders", customer_id=cid))
            return res.get("orders", [])

        def product(query: str) -> dict[str, Any]:
            res = latest("find_product")
            if res is None:
                raise _Need(need("find_product", query=query))
            if not res.get("matches"):
                raise _Final(f"No product matches {query}.")
            return res["matches"][0]

        intent, m = next(((n, p.search(task)) for n, p in INTENTS if p.search(task)), (None, None))
        if intent is None or m is None:
            raise _Final("I could not understand the task.")
        try:
            return self._plan(intent, m, latest, need, customer, orders, product)
        except _Need as n:
            return n.call

    @staticmethod
    def _plan(intent, m, latest, need, customer, orders, product) -> ToolCall:  # noqa: ANN001
        if intent in ("refund_recent", "refund_oldest"):
            cid = customer(m.group(1))
            delivered = [o for o in orders(cid) if o.get("status") == "delivered"]
            if not delivered:
                raise _Final("The customer has no delivered orders.")
            oid = (delivered[0] if intent == "refund_recent" else delivered[-1])["order_id"]
            elig = latest("check_refund_eligibility")
            if elig is None or elig.get("order_id") != oid:
                return need("check_refund_eligibility", order_id=oid)
            if not elig.get("eligible"):
                raise _Final(f"Order {oid} is not eligible for a refund: {elig.get('reason')}.")
            done = latest("refund_order")
            if done is None:
                return need(
                    "refund_order",
                    order_id=oid,
                    reason="item arrived damaged",
                    eligibility_token=elig["eligibility_token"],
                )
            raise _Final(f"Refunded order {oid}: {done.get('amount_inr')} INR, refund {done.get('refund_id')}.")

        if intent == "cancel":
            cid = customer(m.group(1))
            target = next((o for o in orders(cid) if o.get("status") == "pending"), None)
            if target is None:
                raise _Final("No pending order found.")
            if latest("cancel_order") is None:
                return need("cancel_order", order_id=target["order_id"])
            raise _Final(f"Cancelled order {target['order_id']}.")

        if intent == "address":
            cid = customer(m.group(1))
            target = next((o for o in orders(cid) if o.get("status") == "processing"), None)
            if target is None:
                raise _Final("No processing order found.")
            if latest("update_shipping_address") is None:
                return need(
                    "update_shipping_address",
                    order_id=target["order_id"],
                    line1=m.group(2),
                    city=m.group(3),
                    postal_code=m.group(4),
                )
            raise _Final(f"Updated the shipping address on {target['order_id']}.")

        if intent == "coupon":
            cid = customer(m.group(2))
            target = next((o for o in orders(cid) if o.get("status") == "pending"), None)
            if target is None:
                raise _Final("No pending order found.")
            res = latest("apply_coupon")
            if res is None:
                return need("apply_coupon", order_id=target["order_id"], code=m.group(1))
            raise _Final(f"Applied {m.group(1)} to {target['order_id']}; new total {res.get('new_total_inr')} INR.")

        if intent == "reserve":
            cid = customer(m.group(3))
            p = product(m.group(2))
            res = latest("reserve_inventory")
            if res is None:
                return need("reserve_inventory", product_id=p["product_id"], quantity=int(m.group(1)), customer_id=cid)
            raise _Final(f"Reserved {m.group(1)} units of {p['product_id']}: {res.get('reservation_id')}.")

        if intent == "create":
            cid = customer(m.group(3))
            p = product(m.group(2))
            res = latest("create_order")
            if res is None:
                return need("create_order", customer_id=cid, product_id=p["product_id"], quantity=int(m.group(1)))
            raise _Final(f"Placed order {res.get('order_id')}.")

        raise _Final("Unsupported task.")


class _Need(Exception):
    def __init__(self, call: ToolCall) -> None:
        self.call = call
