import asyncio

import pytest

from tokenos.compaction import compact_result
from tokenos.controller import BaselineController, HeuristicController, extract_features
from tokenos.envs.commerce.server import build_server
from tokenos.envs.commerce.state import CommerceState
from tokenos.envs.commerce.tasks import TASKS, changed_records
from tokenos.ledger import Ledger
from tokenos.llm.openai_responses import OpenAIResponsesAdapter
from tokenos.mcp_adapter import SDKv2Adapter
from tokenos.models import BudgetConfig, LLMRequest, Message, ToolCall, Usage
from tokenos.pricing import billed_cost
from tokenos.tools.registry import ToolRegistry


@pytest.fixture(scope="module")
def registry() -> ToolRegistry:
    async def load():
        async with SDKv2Adapter(build_server(CommerceState())) as mcp:
            return ToolRegistry(await mcp.list_tools())

    return asyncio.run(load())


def test_mcp_exposes_sixteen_tools_with_side_effects(registry):
    assert len(registry.tools) == 16
    sides = {t.name: t.side_effect for t in registry.tools}
    assert sides["cancel_order"] == "destructive"
    assert sides["find_customer"] == "read"
    assert all(t.schema_tokens > 0 for t in registry.tools)


def test_controller_never_sends_tool_tasks_to_direct():
    c = HeuristicController()
    for t in TASKS.values():
        assert c.allocate(t.prompt, BudgetConfig()).policy != "DIRECT", t.task_id


def test_controller_budgets_fit_the_per_call_cap():
    a = HeuristicController().allocate(next(iter(TASKS.values())).prompt, BudgetConfig(per_call_cap=4000))
    assert sum(a.component_budgets.values()) <= 4000
    assert a.effort in ("low", "medium", "high")
    assert a.max_output_tokens == a.reasoning_reserve + a.answer_reserve


def test_features_detect_email_entity():
    f = extract_features("Refund the order for a.b@example.com")
    assert f.entities == 1 and f.needs_tools


def test_tool_retrieval_recall_on_benchmark(registry):
    c = HeuristicController()
    misses = []
    for t in TASKS.values():
        a = c.allocate(t.prompt, BudgetConfig())
        chosen = {x.name for x in registry.select(t.prompt, a.component_budgets["tool_schema"], a.tool_top_k)}
        if not set(t.gold_tools) <= chosen:
            misses.append(t.task_id)
    assert not misses


def test_tool_selection_respects_schema_budget(registry):
    chosen = registry.select("refund order customer", token_budget=300, top_k=10)
    assert sum(t.schema_tokens for t in chosen) <= 300


def test_ledger_tracks_remaining_and_affordability():
    led = Ledger(BudgetConfig(per_call_cap=1000, per_task_budget=1000))
    led.record(1, 500, Usage(input_tokens=600, output_tokens=100), 0.001)
    assert led.remaining == 300
    assert led.can_afford(200, 100) and not led.can_afford(250, 100)
    assert led.estimate_error() == pytest.approx(100 / 600)


def test_billed_cost_separates_cached_tokens():
    u = Usage(input_tokens=1_000_000, cached_input_tokens=500_000, output_tokens=0)
    assert billed_cost("gpt-5.6-luna", u) == pytest.approx(0.5 * 0.20 + 0.5 * 0.02)


def test_compaction_keeps_ids_and_drops_nested_detail():
    st = CommerceState()
    raw = st.list_orders("C101")
    small = compact_result(raw, "ev-1")
    first = small["orders"][0]
    assert {"order_id", "status", "delivered_at", "total_inr"} <= first.keys()
    assert "items" not in first and "timeline" not in first
    assert small["_evidence_ref"] == "ev-1"


def test_refund_requires_eligibility_token_and_window():
    st = CommerceState()
    old = [o for o in st.orders.values() if o["status"] == "delivered"][1]["order_id"]
    assert st.check_refund_eligibility(old)["eligible"] is False
    recent = next(o for o in st.orders.values() if o["status"] == "delivered")["order_id"]
    assert "error" in st.refund_order(recent, "x", "WRONG")
    tok = st.check_refund_eligibility(recent)["eligibility_token"]
    assert st.refund_order(recent, "x", tok)["status"] == "completed"


def test_checkers_reject_a_no_op_run():
    for t in TASKS.values():
        if t.intent == "refund_oldest":
            continue  # correct behaviour for this intent is to change nothing
        st = CommerceState()
        ok, _ = t.check(st.snapshot(), st.snapshot(), "")
        assert not ok, t.task_id


def test_changed_records_detects_new_rows():
    st = CommerceState()
    before = st.snapshot()
    st.create_order("C101", "P101", 1)
    assert any(tbl == "orders" for tbl, _ in changed_records(before, st.snapshot()))


def test_openai_body_and_parse_roundtrip(registry):
    req = LLMRequest(
        model="gpt-5.6-luna",
        system="sys",
        tools=registry.tools[:2],
        effort="low",
        max_output_tokens=900,
        cache_key="run-1",
        messages=[
            Message(kind="user", content="hi"),
            Message(kind="tool_call", tool_call=ToolCall(call_id="c1", name="find_customer", arguments={"query": "a"})),
            Message(kind="tool_result", call_id="c1", content='{"count":0}'),
        ],
    )
    body = OpenAIResponsesAdapter.build_body(req)
    assert body["reasoning"] == {"effort": "low"} and body["max_output_tokens"] == 900
    assert [i.get("type", "message") for i in body["input"]] == ["message", "function_call", "function_call_output"]
    resp = OpenAIResponsesAdapter.parse(
        {
            "status": "completed",
            "output": [
                {"type": "function_call", "call_id": "c2", "name": "list_orders", "arguments": '{"customer_id":"C101"}'}
            ],
            "usage": {
                "input_tokens": 1200,
                "input_tokens_details": {"cached_tokens": 1024},
                "output_tokens": 80,
                "output_tokens_details": {"reasoning_tokens": 50},
            },
        }
    )
    assert resp.tool_calls[0].arguments == {"customer_id": "C101"}
    assert resp.usage.cached_input_tokens == 1024 and resp.usage.reasoning_tokens == 50


def test_baseline_controller_exposes_everything():
    a = BaselineController().allocate("anything", BudgetConfig())
    assert a.policy == "BASELINE_FULL" and a.effort == "medium"
