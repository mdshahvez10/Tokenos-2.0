import asyncio

import pytest
from sqlalchemy import create_engine, inspect, text

from tokenos.cache import CACHE_MIN_TOKENS, plan_cache, simulate_input_cost
from tokenos.compaction import compact_result
from tokenos.controller import BaselineController, HeuristicController, extract_features
from tokenos.envs.catalog import CORE_SIZE, MAX_CATALOG, build_servers
from tokenos.envs.sandbox import SandboxState
from tokenos.envs.tasks import TASKS, changed_records
from tokenos.eval.cli import paired_vs_baseline
from tokenos.ledger import Ledger
from tokenos.llm.mock import MockLLM
from tokenos.llm.openai_responses import OpenAIResponsesAdapter
from tokenos.mcp_adapter import MultiServerAdapter
from tokenos.models import BudgetConfig, LLMRequest, Message, RunResult, ToolCall, ToolSpec, Usage
from tokenos.pricing import billed_cost
from tokenos.storage import db as dbmod
from tokenos.tokens import count_text
from tokenos.tools.embeddings import HashingEmbedder, cosine
from tokenos.tools.registry import ToolRegistry
from tokenos.tools.render import clean_schema, first_sentence, render


def load_registry(size: int, model: str = "mock") -> ToolRegistry:
    async def load():
        async with MultiServerAdapter(build_servers(SandboxState(), size)) as mcp:
            return ToolRegistry(await mcp.list_tools(), model=model)

    return asyncio.run(load())


@pytest.fixture(scope="module")
def reg25() -> ToolRegistry:
    return load_registry(25)


@pytest.fixture(scope="module")
def reg250() -> ToolRegistry:
    return load_registry(250)


# ---------------------------------------------------------------- catalogue
@pytest.mark.parametrize("size", [25, 50, 100, 250])
def test_catalogue_has_exact_size_and_unique_names(size):
    reg = load_registry(size)
    assert len(reg.tools) == size and len({t.name for t in reg.tools}) == size


def test_catalogue_bounds():
    assert CORE_SIZE == 25 and MAX_CATALOG >= 250
    with pytest.raises(ValueError):
        build_servers(SandboxState(), 10)


def test_side_effect_metadata(reg25):
    sides = {t.name: t.side_effect for t in reg25.tools}
    assert sides["cancel_order"] == "destructive" and sides["find_customer"] == "read"
    assert sides["create_event"] == "write" and sides["find_free_slots"] == "read"


def test_calling_a_write_distractor_fails_the_task():
    st = SandboxState()
    before = st.snapshot()
    st.record_billing_refund("pay-1", 100)  # what refund_payment does
    task = TASKS["refund-C101"]
    ok, _ = task.check(before, st.snapshot(), "")
    assert not ok
    assert any(t == "billing" for t, _ in changed_records(before, st.snapshot()))


def test_calendar_rejects_overlaps_and_off_hours():
    st = SandboxState()
    assert "error" in st.create_event("x", "2026-11-05", "11:30", 30, "C101")  # overlaps 11:00 stand-up
    assert "error" in st.create_event("x", "2026-11-05", "08:00", 30, "C101")
    assert "event_id" in st.create_event("x", "2026-11-05", "10:00", 30, "C101")


def test_every_scheduled_task_slot_is_free():
    st = SandboxState()
    for t in TASKS.values():
        if t.intent in ("schedule_callback", "cancel_and_follow_up"):
            day, start = t.prompt.split(" on ")[1].split(" at ")
            assert start.rstrip(".") in st.find_free_slots(day)["free_30min_slots"], t.task_id


def test_checkers_reject_a_no_op_run():
    for t in TASKS.values():
        if t.intent == "refund_oldest":
            continue  # correct behaviour for this intent is to change nothing
        st = SandboxState()
        assert not t.check(st.snapshot(), st.snapshot(), "")[0], t.task_id


def test_refund_oldest_reason_is_ok_on_success():
    t = TASKS["refund-old-C101"]
    st = SandboxState()
    assert t.check(st.snapshot(), st.snapshot(), "Order O402 is not eligible for a refund.") == (True, "ok")


# ---------------------------------------------------------------- controller
def test_controller_never_sends_tool_tasks_to_direct():
    c = HeuristicController()
    for t in TASKS.values():
        assert c.allocate(t.prompt, BudgetConfig()).policy != "DIRECT", t.task_id


def test_cross_domain_task_is_multi_step():
    assert HeuristicController().allocate(TASKS["cancel-follow-C101"].prompt, BudgetConfig()).policy == "MULTI_STEP"


def test_controller_budgets_fit_the_per_call_cap():
    a = HeuristicController().allocate(next(iter(TASKS.values())).prompt, BudgetConfig(per_call_cap=4000))
    assert sum(a.component_budgets.values()) <= 4000
    assert a.max_output_tokens == a.reasoning_reserve + a.answer_reserve


def test_features_count_people_and_emails():
    assert extract_features("Schedule a callback with Aarav Shah").entities == 1
    assert extract_features("Refund the order for a.b@example.com").entities == 1


def test_baseline_controller_exposes_everything():
    a = BaselineController().allocate("anything", BudgetConfig())
    assert a.policy == "BASELINE_FULL" and a.effort == "medium"


# ---------------------------------------------------------------- retrieval
@pytest.mark.parametrize("which", ["reg25", "reg250"])
def test_retrieval_finds_every_gold_tool(which, request):
    reg = request.getfixturevalue(which)
    c = HeuristicController()
    misses = []
    for t in TASKS.values():
        a = c.allocate(t.prompt, BudgetConfig())
        sel = reg.select(t.prompt, a.component_budgets["tool_schema"], a.tool_top_k)
        if not set(t.gold_tools) <= sel.names:
            misses.append(t.task_id)
    assert not misses


def test_dependency_bundling_pulls_in_producers(reg250):
    sel = reg250.select("Refund the most recent delivered order for aarav.shah@example.com.", 5000, top_k=1)
    first = sel.tools[0].name
    assert first == "refund_order"
    assert {"check_refund_eligibility", "list_orders", "find_customer"} <= set(sel.bundled[first])


def test_literal_ids_need_no_producer(reg25):
    sel = reg25.select("Add the note 'called' to order O401.", 5000, top_k=1)
    assert sel.tools[0].name == "add_order_note" and not sel.bundled


def test_near_duplicates_are_suppressed():
    base = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
    desc = "Search the customer directory by email address or name and return matching customers."
    tools = [
        ToolSpec(name="find_customer", description=desc, input_schema=base, side_effect="read"),
        ToolSpec(name="find_customer_v2", description=desc, input_schema=base, side_effect="read"),
        ToolSpec(name="cancel_order", description="Cancel an order.", input_schema=base, side_effect="write"),
    ]
    reg = ToolRegistry(tools, model="mock")
    sel = reg.select("find the customer by email", 5000, top_k=2)
    assert len({"find_customer", "find_customer_v2"} & sel.names) == 1
    assert sel.suppressed


def test_schema_budget_is_respected(reg250):
    sel = reg250.select("refund order customer", token_budget=300, top_k=10)
    assert sum(t.schema_tokens for t in sel.tools) <= 300


def test_render_keeps_title_parameter_and_drops_metadata():
    schema = {
        "title": "createArgs",
        "type": "object",
        "properties": {"title": {"title": "Title", "type": "string"}},
        "required": ["title"],
    }
    cleaned = clean_schema(schema)
    assert "title" not in cleaned and cleaned["properties"]["title"] == {"type": "string"}
    t = ToolSpec(name="x", description="First sentence. Second one.", input_schema=schema)
    assert render(t, "compact").description == "First sentence." and render(t, "raw").input_schema == schema
    assert first_sentence("One. Two.") == "One."


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder()
    a, b = e.embed(["refund an order"])[0], e.embed(["refund an order"])[0]
    assert a == b and cosine(a, a) == pytest.approx(1.0)
    assert cosine(a, e.embed(["refund the orders"])[0]) > cosine(a, e.embed(["book a meeting room"])[0])


# ---------------------------------------------------------------- tokens and cache
def test_token_estimates_are_calibrated_to_luna():
    assert count_text("x" * 4000, "gpt-5.6-luna") == 765
    assert count_text("x" * 4000, None) == 1000


def test_simulated_cost_uses_cache_only_past_threshold():
    cost_small, cached_small = simulate_input_cost(900, 4, "gpt-5.6-luna", growth=50)
    assert cached_small == 0
    cost_big, cached_big = simulate_input_cost(1100, 4, "gpt-5.6-luna", growth=50)
    assert cached_big == 1100 + 1150 + 1200 and cost_big < cost_small


def _cand(name: str, tokens: int) -> ToolSpec:
    return ToolSpec(name=name, description="d", input_schema={}, schema_tokens=tokens)


def test_cache_planner_fills_when_cheaper():
    plan = plan_cache(
        first_prompt=850,
        candidates=[_cand(f"t{i}", 90) for i in range(5)],
        expected_calls=4,
        model="gpt-5.6-luna",
        per_call_cap=6000,
    )
    assert plan.strategy == "fill" and plan.first_prompt_fill >= CACHE_MIN_TOKENS
    assert plan.fill_cost < plan.lean_cost


def test_cache_planner_stays_lean_when_it_cannot_help():
    already = plan_cache(
        first_prompt=1500, candidates=[_cand("t", 90)], expected_calls=4, model="gpt-5.6-luna", per_call_cap=6000
    )
    one_call = plan_cache(
        first_prompt=500, candidates=[_cand("t", 900)], expected_calls=1, model="gpt-5.6-luna", per_call_cap=6000
    )
    too_few = plan_cache(
        first_prompt=500, candidates=[_cand("t", 50)], expected_calls=4, model="gpt-5.6-luna", per_call_cap=6000
    )
    assert already.strategy == one_call.strategy == too_few.strategy == "lean"


def test_mock_cache_rule():
    MockLLM.reset_cache()
    mock = MockLLM()
    assert mock._cached_tokens("k", "a" * 6000) == 0  # nothing before
    assert mock._cached_tokens("k", "a" * 6000 + "b") >= CACHE_MIN_TOKENS  # ~1,148-token shared prefix
    assert mock._cached_tokens("k2", "c" * 4000) == 0
    assert mock._cached_tokens("k2", "c" * 4000 + "d") == 0  # ~765-token shared prefix: under the minimum
    assert mock._cached_tokens(None, "a" * 9000) == 0


# ---------------------------------------------------------------- storage
def test_migration_adds_v02_columns_to_a_v01_database(tmp_path):
    url = f"sqlite:///{tmp_path}/old.db"
    eng = create_engine(url)
    with eng.begin() as c:
        c.execute(
            text(
                "CREATE TABLE runs (run_id VARCHAR(36) PRIMARY KEY, created_at TIMESTAMP, task_id VARCHAR(64),"
                " mode VARCHAR(16), model VARCHAR(64), status VARCHAR(24))"
            )
        )
        c.execute(text("INSERT INTO runs VALUES ('old', '2026-11-29', 'refund-C101', 'baseline', 'mock', 'completed')"))
    added = dbmod._migrate(eng)
    cols = {c["name"] for c in inspect(eng).get_columns("runs")}
    assert {"catalog_size", "cache_strategy", "config", "distractor_calls"} <= cols
    assert "runs.catalog_size" in added
    with eng.connect() as c:
        assert c.execute(text("SELECT task_id FROM runs")).scalar() == "refund-C101"


# ---------------------------------------------------------------- misc
def test_ledger_tracks_remaining_and_affordability():
    led = Ledger(BudgetConfig(per_call_cap=1000, per_task_budget=1000))
    led.record(1, 500, Usage(input_tokens=600, output_tokens=100), 0.001)
    assert led.remaining == 300
    assert led.can_afford(200, 100) and not led.can_afford(250, 100)


def test_billed_cost_separates_cached_tokens():
    u = Usage(input_tokens=1_000_000, cached_input_tokens=500_000, output_tokens=0)
    assert billed_cost("gpt-5.6-luna", u) == pytest.approx(0.5 * 0.20 + 0.5 * 0.02)


def test_compaction_keeps_ids_and_drops_nested_detail():
    small = compact_result(SandboxState().list_orders("C101"), "ev-1")
    first = small["orders"][0]
    assert {"order_id", "status", "delivered_at", "total_inr"} <= first.keys()
    assert "items" not in first and small["_evidence_ref"] == "ev-1"


def _rr(task: str, mode: str, ok: bool, cost: float) -> RunResult:
    return RunResult(
        run_id=f"{task}{mode}",
        task_id=task,
        mode=mode,
        model="mock",
        status="completed",
        success=ok,
        billed_cost_usd=cost,
    )


def test_paired_comparison_reports_ci_and_mcnemar():
    base = [_rr(f"t{i}", "baseline", True, 2.0) for i in range(20)]
    other = [_rr(f"t{i}", "tokenos", i != 0, 1.0) for i in range(20)]
    out = paired_vs_baseline(base, other)
    assert out["cost_change_vs_baseline"] == pytest.approx(-0.5)
    assert out["cost_change_ci95_low"] <= -0.5 <= out["cost_change_ci95_high"]
    assert out["success_only_baseline"] == 1 and out["mcnemar_p"] == 1.0


def test_openai_body_and_parse_roundtrip(reg25):
    req = LLMRequest(
        model="gpt-5.6-luna",
        system="sys",
        tools=reg25.tools[:2],
        effort="low",
        max_output_tokens=900,
        cache_key="tokenos-abc",
        messages=[
            Message(kind="user", content="hi"),
            Message(kind="tool_call", tool_call=ToolCall(call_id="c1", name="find_customer", arguments={"query": "a"})),
            Message(kind="tool_result", call_id="c1", content='{"count":0}'),
        ],
    )
    body = OpenAIResponsesAdapter.build_body(req)
    assert body["reasoning"] == {"effort": "low"} and body["prompt_cache_key"] == "tokenos-abc"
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
    assert resp.tool_calls[0].arguments == {"customer_id": "C101"} and resp.usage.cached_input_tokens == 1024


# ---------------------------------------------------------------- calibration (v1.0)
LUNA_CHECK = [  # (system+task, tool schema, history) planned with OLD v0.2 factors, and Luna's real input tokens
    (80, 1053, 0, 909),
    (80, 1053, 63, 1014),
    (80, 1053, 239, 1303),
    (80, 1053, 272, 1362),
    (91, 1020, 0, 900),
    (91, 1020, 65, 1009),
    (91, 1020, 241, 1300),
    (91, 1020, 281, 1377),
    (91, 1020, 334, 1468),
    (90, 1029, 0, 907),
    (90, 1029, 65, 1013),
    (90, 1029, 241, 1301),
]


def _current_rows(schema=1.05, traj=0.95):
    """Rows as the current factors would plan them, with a small true correction."""
    return [(85, sch, tr, round(85 + schema * sch + traj * tr)) for sch in (620, 650, 700) for tr in (0, 60, 180, 250)]


def test_calibration_fit_recovers_a_small_correction():
    from tokenos.calibration import fit

    cal = fit(_current_rows())
    assert cal.schema == pytest.approx(1.05, abs=0.01) and cal.trajectory == pytest.approx(0.95, abs=0.01)
    assert cal.max_abs_error < 2


def test_calibration_rejects_rows_planned_with_old_factors():
    # luna-check3 regression: old-factor rows fit schema ~0.6-0.8, which would shrink schemas twice.
    from tokenos.calibration import fit

    cal = fit(LUNA_CHECK)
    assert cal.schema == 1.0 and cal.trajectory == 1.0


def test_calibration_needs_enough_rows_and_sane_values():
    from tokenos.calibration import fit

    assert fit(LUNA_CHECK[:5]).schema == 1.0
    assert fit([(0, 100, 10, 1000)] * 20).rows == 20  # degenerate (no variation): falls back to 1.0
    assert fit([(0, 100, 10, 1000)] * 20).schema == 1.0


def test_component_factors_match_luna_on_the_first_call():
    # cancel-C101, call 1: 80 text tokens + 1,053 planned-v0.2 schema tokens -> Luna counted 909.
    from tokenos.tokens import factor

    v02_schema_factor = 0.765
    real_schema = 1053 / v02_schema_factor * factor("gpt-5.6-luna", "tool_schema")
    assert abs(80 + real_schema - 909) < 15


def test_planner_fills_in_real_tokens_with_learned_multiplier():
    cands = [_cand(f"t{i}", 100) for i in range(8)]
    plan = plan_cache(
        first_prompt=900, candidates=cands, expected_calls=4, model="gpt-5.6-luna", per_call_cap=6000, schema_mult=0.8
    )
    assert plan.strategy == "fill" and plan.first_prompt_fill >= CACHE_MIN_TOKENS + 128
    assert len(plan.fill_tools) == 4  # 4 x 80 real tokens takes 900 past 1,152


def test_refund_if_eligible_task_has_one_reading():
    p = TASKS["refund-old-C101"].prompt
    assert p.startswith("Check whether the oldest delivered order") and "otherwise change nothing" in p


def test_learn_reads_logged_calls(tmp_path):
    from tokenos import CONTROLLER_VERSION
    from tokenos.calibration import clear_cache, learn
    from tokenos.storage.db import Store, get_engine

    store = Store(get_engine(f"sqlite:///{tmp_path}/cal.db"))

    def log(rows, version):
        run_id = store.create_run(task_id="cancel-C101", mode="tokenos", model="gpt-5.6-luna", budget={})
        store.update_run(run_id, controller_version=version)
        for i, (txt, sch, traj, actual) in enumerate(rows):
            store.add_usage(
                run_id,
                step=i + 1,
                retry=False,
                model="gpt-5.6-luna",
                input_tokens=actual,
                breakdown={"system": txt, "task": 0, "tool_schema": sch, "trajectory": traj},
            )

    log(LUNA_CHECK * 3, "v0.1.0")  # many old-factor rows, newer ids than nothing yet
    log(_current_rows(), CONTROLLER_VERSION)
    log(LUNA_CHECK * 3, "v0.2.2-cache-aware-calibrated")  # newest rows, but another controller
    clear_cache()
    cal = learn(store, "gpt-5.6-luna")
    assert cal.rows == 12 and cal.schema == pytest.approx(1.05, abs=0.01)
