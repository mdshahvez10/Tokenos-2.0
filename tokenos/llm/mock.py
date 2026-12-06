"""Deterministic mock LLM for tests, CI and offline development.

It behaves like a careful tool-calling model on the benchmark tasks:
- it reads only the request (task text, tool list, transcript), never task metadata;
- it can only call tools that were actually exposed to it;
- it only uses facts visible in its context (compacted or externalized results are
  re-fetched, as a real agent would);
- like GPT-5.6 Luna in the v0.1 run, it issues independent lookups in parallel
  (customer and product in one turn).

Usage is reported the way Luna reported it in results/luna-v0.1:
- token counts use the Luna-calibrated estimate (tokens.TOKEN_FACTOR);
- prompt caching: once the previous request with the same cache key shares a prefix
  of at least 1,024 tokens, that prefix is billed as cached. The observed cached
  counts were not multiples of 128, so no 128-token rounding is applied;
- reasoning tokens depend on effort.

It never calls a distractor, so it measures token and cost effects, not distractor
confusion. Report research numbers only from real models.
"""

from __future__ import annotations

import json
import re
from typing import Any

from tokenos.models import LLMRequest, LLMResponse, ToolCall, Usage
from tokenos.tokens import count_json, count_text
from tokenos.tools.registry import tool_wire_format

CACHE_MIN_TOKENS = 1024
EMAIL = r"[\w.+-]+@[\w-]+\.[a-z]+"
DATE, TIME = r"(\d{4}-\d{2}-\d{2})", r"(\d{2}:\d{2})"
INTENTS: list[tuple[str, re.Pattern[str]]] = [
    ("refund_recent", re.compile(rf"Refund the most recent delivered order for ({EMAIL})")),
    ("refund_oldest", re.compile(rf"Check whether the oldest delivered order for ({EMAIL}) is still eligible")),
    (
        "cancel_follow",
        re.compile(
            rf"Cancel the latest pending order for (.+?) and schedule a (\d+)-minute follow-up call with them on {DATE} at {TIME}"
        ),
    ),
    ("cancel", re.compile(r"Cancel the latest pending order for (.+?)\.$")),
    ("address", re.compile(r"Change the shipping address on (.+?)'s processing order to (.+?), (.+?), (\d+)\.")),
    ("coupon", re.compile(rf"Apply coupon (\w+) to the pending order of ({EMAIL})")),
    ("reserve", re.compile(rf"Reserve (\d+) units of the (.+?) for ({EMAIL})")),
    ("create", re.compile(rf"Place an order for (\d+) (.+?) for ({EMAIL})")),
    ("ticket", re.compile(rf"Open a (\w+)-priority support ticket for ({EMAIL}) with the subject '(.+?)'")),
    ("callback", re.compile(rf"Schedule a (\d+)-minute callback with (.+?) on {DATE} at {TIME}")),
]
REASONING_BASE = {"low": 15, "medium": 40, "high": 120}


class _Final(Exception):
    def __init__(self, text: str) -> None:
        self.text = text


class _Need(Exception):
    def __init__(self, *calls: ToolCall) -> None:
        self.calls = list(calls)


class MockLLM:
    name = "mock"
    _prefix_cache: dict[str, str] = {}

    async def generate(self, request: LLMRequest) -> LLMResponse:
        parts = self._parts(request)
        serialized = "\n".join(text for text, _ in parts)
        input_tokens = _count_prefix(parts, len(serialized))
        cached = self._cached_tokens(request.cache_key, serialized, parts)

        obs = self._observations(request)
        if not request.tools:  # plain conversation (the Playground's chat): an extractive answer
            text = self._chat_answer(request)
            out = REASONING_BASE[request.effort] + count_text(text, "mock") + 5
            return LLMResponse(
                text=text,
                usage=Usage(
                    input_tokens=input_tokens,
                    cached_input_tokens=cached,
                    output_tokens=out,
                    reasoning_tokens=REASONING_BASE[request.effort],
                ),
            )
        try:
            calls = self._next_calls(request, obs)
            answer_tokens = sum(count_json({"name": c.name, "arguments": c.arguments}, "mock") + 12 for c in calls)
            text = ""
        except _Final as f:
            text, calls = f.text, []
            answer_tokens = count_text(text, "mock") + 5

        reasoning = REASONING_BASE[request.effort] + 3 * len(obs)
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
    def _parts(req: LLMRequest) -> list[tuple[str, str]]:
        """The request as the provider sees it: (text, kind) in order."""
        parts = [
            (req.system, "text"),
            (json.dumps([tool_wire_format(t) for t in req.tools], separators=(",", ":")), "tool_schema"),
        ]
        for i, m in enumerate(req.messages):
            if m.kind == "tool_call" and m.tool_call:
                parts.append((json.dumps({"call": m.tool_call.name, "args": m.tool_call.arguments}), "trajectory"))
            else:
                # Prose (a chat, or the task) counts as text; JSON tool results as trajectory.
                parts.append((m.content, "text" if i == 0 or not req.tools else "trajectory"))
        return parts

    @staticmethod
    def _chat_answer(req: LLMRequest) -> str:
        """Offline stand-in for a chat answer: the context sentence that best matches the question."""
        question = req.messages[-1].content if req.messages else ""
        q = {w for w in re.findall(r"[a-z0-9]+", question.lower()) if len(w) > 3}
        best, best_score = "", 0
        for m in req.messages[:-1]:
            for sent in re.split(r"(?<=[.!?])\s+", m.content):
                score = len(q & set(re.findall(r"[a-z0-9]+", sent.lower())))
                if score > best_score:
                    best, best_score = sent.strip(), score
        if not best:
            return "(offline mock) I have nothing in context that answers this."
        return "(offline mock) " + " ".join(best.split()[:60])

    def _cached_tokens(self, key: str | None, serialized: str, parts: list[tuple[str, str]] | None = None) -> int:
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
        tokens = _count_prefix(parts, common) if parts else count_text(serialized[:common], "mock")
        return tokens if tokens >= CACHE_MIN_TOKENS else 0

    @classmethod
    def reset_cache(cls) -> None:
        cls._prefix_cache.clear()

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

    def _next_calls(self, req: LLMRequest, obs: list[tuple[str, dict[str, Any]]]) -> list[ToolCall]:
        task = req.messages[0].content
        available = {t.name for t in req.tools}
        counter = [len(obs)]

        def latest(name: str) -> dict[str, Any] | None:
            for n, payload in reversed(obs):
                if n == name and "_externalized" not in payload:
                    return payload
            return None

        for _, payload in obs[-2:]:
            if "error" in payload:
                raise _Final(f"The task failed: {payload['error']}")

        def need(name: str, **args: Any) -> ToolCall:
            if name not in available:
                raise _Final(f"I cannot complete this task: no tool available to run {name}.")
            counter[0] += 1
            return ToolCall(call_id=f"call_{counter[0]}", name=name, arguments=args)

        intent, m = next(((n, p.search(task)) for n, p in INTENTS if p.search(task)), (None, None))
        if intent is None or m is None:
            raise _Final("I could not understand the task.")
        try:
            return _plan(intent, m, latest, need)
        except _Need as n:
            return n.calls


def _customer(latest, need, query: str) -> str:  # noqa: ANN001
    res = latest("find_customer")
    if res is None:
        raise _Need(need("find_customer", query=query))
    matches = res.get("matches") or []
    if not matches or "customer_id" not in matches[0]:
        raise _Final(f"No customer found for {query}.")
    return matches[0]["customer_id"]


def _orders(latest, need, cid: str) -> list[dict[str, Any]]:  # noqa: ANN001
    res = latest("list_orders")
    if res is None:
        raise _Need(need("list_orders", customer_id=cid))
    return res.get("orders", [])


def _customer_and_product(latest, need, email: str, pname: str) -> tuple[str, dict[str, Any]]:  # noqa: ANN001
    c, p = latest("find_customer"), latest("find_product")
    missing = []
    if c is None:
        missing.append(need("find_customer", query=email))
    if p is None:
        missing.append(need("find_product", query=pname))
    if missing:
        raise _Need(*missing)  # independent lookups go out in parallel, as Luna does
    if not c.get("matches"):
        raise _Final(f"No customer found for {email}.")
    if not p.get("matches"):
        raise _Final(f"No product matches {pname}.")
    return c["matches"][0]["customer_id"], p["matches"][0]


def _plan(intent: str, m: re.Match[str], latest, need) -> list[ToolCall]:  # noqa: ANN001, C901
    if intent in ("refund_recent", "refund_oldest"):
        cid = _customer(latest, need, m.group(1))
        delivered = [o for o in _orders(latest, need, cid) if o.get("status") == "delivered"]
        if not delivered:
            raise _Final("The customer has no delivered orders.")
        oid = (delivered[0] if intent == "refund_recent" else delivered[-1])["order_id"]
        elig = latest("check_refund_eligibility")
        if elig is None or elig.get("order_id") != oid:
            return [need("check_refund_eligibility", order_id=oid)]
        if not elig.get("eligible"):
            raise _Final(f"Order {oid} is not eligible for a refund: {elig.get('reason')}.")
        done = latest("refund_order")
        if done is None:
            return [
                need(
                    "refund_order",
                    order_id=oid,
                    reason="item arrived damaged",
                    eligibility_token=elig["eligibility_token"],
                )
            ]
        raise _Final(f"Refunded order {oid}: {done.get('amount_inr')} INR, refund {done.get('refund_id')}.")

    if intent == "cancel_follow":
        name, minutes, day, start = m.group(1), int(m.group(2)), m.group(3), m.group(4)
        cid = _customer(latest, need, name)
        target = next((o for o in _orders(latest, need, cid) if o.get("status") == "pending"), None)
        if target is None:
            raise _Final("No pending order found.")
        todo = []
        if latest("cancel_order") is None:
            todo.append(need("cancel_order", order_id=target["order_id"]))
        if latest("create_event") is None:
            todo.append(
                need(
                    "create_event",
                    title=f"Follow-up call with {name}",
                    date=day,
                    start_time=start,
                    duration_minutes=minutes,
                    customer_id=cid,
                )
            )
        if todo:
            return todo
        raise _Final(f"Cancelled {target['order_id']} and booked a follow-up on {day} at {start}.")

    if intent == "cancel":
        cid = _customer(latest, need, m.group(1))
        target = next((o for o in _orders(latest, need, cid) if o.get("status") == "pending"), None)
        if target is None:
            raise _Final("No pending order found.")
        if latest("cancel_order") is None:
            return [need("cancel_order", order_id=target["order_id"])]
        raise _Final(f"Cancelled order {target['order_id']}.")

    if intent == "address":
        cid = _customer(latest, need, m.group(1))
        target = next((o for o in _orders(latest, need, cid) if o.get("status") == "processing"), None)
        if target is None:
            raise _Final("No processing order found.")
        if latest("update_shipping_address") is None:
            return [
                need(
                    "update_shipping_address",
                    order_id=target["order_id"],
                    line1=m.group(2),
                    city=m.group(3),
                    postal_code=m.group(4),
                )
            ]
        raise _Final(f"Updated the shipping address on {target['order_id']}.")

    if intent == "coupon":
        cid = _customer(latest, need, m.group(2))
        target = next((o for o in _orders(latest, need, cid) if o.get("status") == "pending"), None)
        if target is None:
            raise _Final("No pending order found.")
        res = latest("apply_coupon")
        if res is None:
            return [need("apply_coupon", order_id=target["order_id"], code=m.group(1))]
        raise _Final(f"Applied {m.group(1)} to {target['order_id']}; new total {res.get('new_total_inr')} INR.")

    if intent == "reserve":
        cid, p = _customer_and_product(latest, need, m.group(3), m.group(2))
        res = latest("reserve_inventory")
        if res is None:
            return [need("reserve_inventory", product_id=p["product_id"], quantity=int(m.group(1)), customer_id=cid)]
        raise _Final(f"Reserved {m.group(1)} units of {p['product_id']}: {res.get('reservation_id')}.")

    if intent == "create":
        cid, p = _customer_and_product(latest, need, m.group(3), m.group(2))
        res = latest("create_order")
        if res is None:
            return [need("create_order", customer_id=cid, product_id=p["product_id"], quantity=int(m.group(1)))]
        raise _Final(f"Placed order {res.get('order_id')}.")

    if intent == "ticket":
        cid = _customer(latest, need, m.group(2))
        res = latest("create_ticket")
        if res is None:
            return [need("create_ticket", customer_id=cid, subject=m.group(3), priority=m.group(1).lower())]
        raise _Final(f"Opened ticket {res.get('ticket_id')}.")

    if intent == "callback":
        minutes, name, day, start = int(m.group(1)), m.group(2), m.group(3), m.group(4)
        cid = _customer(latest, need, name)
        res = latest("create_event")
        if res is None:
            return [
                need(
                    "create_event",
                    title=f"Callback with {name}",
                    date=day,
                    start_time=start,
                    duration_minutes=minutes,
                    customer_id=cid,
                )
            ]
        raise _Final(f"Booked callback {res.get('event_id')} on {day} at {start}.")

    raise _Final("Unsupported task.")


def _count_prefix(parts: list[tuple[str, str]], length: int) -> int:
    """Tokens in the first `length` characters of the joined request, each part at its own factor."""
    total, pos = 0, 0
    for text, kind in parts:
        if pos >= length:
            break
        take = text[: max(0, length - pos)]
        total += count_text(take, "mock", kind)  # type: ignore[arg-type]
        pos += len(text) + 1  # the joining newline
    return total
