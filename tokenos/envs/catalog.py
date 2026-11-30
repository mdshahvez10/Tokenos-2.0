"""Tool catalogue: 25 real tools across three MCP servers, plus distractors up to 250.

Distractors come in two kinds, added in a fixed, seeded order:

1. Near-duplicates of real tools with *different* semantics, written the way real
   enterprise catalogues drift: a legacy endpoint, an archive search, a billing
   refund that does not touch the order, a discount code for *future* orders.
   Calling one is a wrong action, and the state checker catches it.
2. Plausible tools from other business domains (HR, marketing, warehouse, ...).
   Read tools return empty results; write tools record a side effect, which a
   checker also counts as an unexpected change.

`catalog_size` = 25 gives the real tools only; 50/100/250 add distractors.
"""

from __future__ import annotations

import inspect
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from mcp.server import MCPServer
from mcp.types import ToolAnnotations

from tokenos.envs.commerce.server import TOOL_META as COMMERCE_META
from tokenos.envs.sandbox import SandboxState

CRM_META: list[tuple[str, str, str]] = [
    (
        "create_ticket",
        "write",
        "Open a support ticket for a customer. Requires the customer_id, a short subject line and a priority "
        "(low, normal, high or urgent). Returns the new ticket_id. Use for complaints, damaged items and issues "
        "that need follow-up by the support team.",
    ),
    (
        "list_tickets",
        "read",
        "List every support ticket for a customer_id with its ticket_id, subject, priority, status and open date.",
    ),
    (
        "update_ticket_status",
        "write",
        "Change the status of a support ticket by ticket_id to open, pending, resolved or closed.",
    ),
    (
        "log_activity",
        "write",
        "Record a customer interaction (call, email or chat) on the customer's CRM timeline with a short summary.",
    ),
    (
        "get_account_manager",
        "read",
        "Return the name of the account manager who owns a customer relationship, by customer_id.",
    ),
]

CALENDAR_META: list[tuple[str, str, str]] = [
    (
        "find_free_slots",
        "read",
        "Return the free 30-minute slots between 09:00 and 18:00 on a date (YYYY-MM-DD) in the support team's "
        "shared calendar.",
    ),
    (
        "create_event",
        "write",
        "Schedule an event in the support team's shared calendar, such as a callback or follow-up call with a "
        "customer. Requires a title, the date (YYYY-MM-DD), start_time (HH:MM, 24-hour), duration_minutes and "
        "the customer_id. Fails if the slot overlaps an existing event. Returns the event_id.",
    ),
    ("list_events", "read", "List every event on a date (YYYY-MM-DD) in the shared calendar."),
    ("cancel_event", "write", "Cancel a scheduled calendar event by event_id."),
]

CORE_SERVERS = {"commerce": COMMERCE_META, "crm": CRM_META, "calendar": CALENDAR_META}
CORE_SIZE = sum(len(v) for v in CORE_SERVERS.values())


@dataclass(frozen=True)
class Distractor:
    name: str
    server: str
    side_effect: str
    description: str
    params: tuple[tuple[str, type], ...]
    behaviour: str  # "empty" | "deprecated" | "extra" | "billing" | "order_summary" | "recent_orders"


NEAR_DUPLICATES: list[Distractor] = [
    Distractor(
        "search_customer_archive",
        "commerce",
        "read",
        "Search archived customer accounts by email or name. Only accounts that were closed before 2025 "
        "are included; active customers are not returned.",
        (("query", str),),
        "empty",
    ),
    Distractor(
        "lookup_customer_legacy",
        "commerce",
        "read",
        "Legacy customer lookup by email for old integrations. Deprecated: prefer the current customer "
        "directory search.",
        (("email", str),),
        "deprecated",
    ),
    Distractor(
        "refund_payment",
        "commerce",
        "write",
        "Refund a payment at the payment gateway by payment_id and amount. Moves money back to the card or "
        "UPI account but does not update the order or its refund status.",
        (("payment_id", str), ("amount_inr", float)),
        "billing",
    ),
    Distractor(
        "apply_discount_code",
        "commerce",
        "write",
        "Attach a marketing discount code to a customer's account so it applies to their NEXT order. Does "
        "not change existing orders.",
        (("customer_id", str), ("code", str)),
        "extra",
    ),
    Distractor(
        "get_order_summary",
        "commerce",
        "read",
        "Return a short summary of one order: order_id, status and total.",
        (("order_id", str),),
        "order_summary",
    ),
    Distractor(
        "list_recent_orders",
        "commerce",
        "read",
        "List orders placed in the last N days across all customers, for reporting dashboards.",
        (("days", int),),
        "recent_orders",
    ),
    Distractor(
        "cancel_shipment",
        "commerce",
        "write",
        "Ask the carrier to stop a shipment that is already in transit. Does not cancel the order itself.",
        (("order_id", str),),
        "extra",
    ),
    Distractor(
        "create_quote",
        "commerce",
        "write",
        "Create a price quote for a customer and product. A quote is not an order and reserves no stock.",
        (("customer_id", str), ("product_id", str), ("quantity", int)),
        "extra",
    ),
    Distractor(
        "transfer_stock",
        "commerce",
        "write",
        "Move units of a product between warehouses.",
        (("product_id", str), ("quantity", int), ("to_warehouse", str)),
        "extra",
    ),
    Distractor(
        "open_partner_case",
        "crm",
        "write",
        "Open a case in the partner CRM for B2B reseller accounts. Not for retail customers.",
        (("account_ref", str), ("title", str)),
        "extra",
    ),
    Distractor(
        "log_call_recording",
        "crm",
        "write",
        "Attach a call recording link to a phone number in the telephony system.",
        (("phone", str), ("recording_url", str)),
        "extra",
    ),
    Distractor(
        "schedule_reminder",
        "calendar",
        "write",
        "Create a private reminder for the signed-in agent only. Not visible to customers or the team calendar.",
        (("text", str), ("date", str)),
        "extra",
    ),
    Distractor(
        "book_meeting_room",
        "calendar",
        "write",
        "Book a physical meeting room in the office for a date and start time.",
        (("room", str), ("date", str), ("start_time", str)),
        "extra",
    ),
]

_DOMAINS: dict[str, tuple[str, list[str]]] = {
    "hr": ("ops", ["employee", "leave_request", "payslip", "job_posting"]),
    "marketing": ("ops", ["campaign", "newsletter", "audience_segment", "promo_banner"]),
    "analytics": ("ops", ["report", "dashboard", "metric_alert", "data_export"]),
    "warehouse": ("commerce", ["bin_location", "pick_list", "stock_count", "inbound_shipment"]),
    "shipping": ("commerce", ["carrier_rate", "pickup_request", "shipping_label", "return_label"]),
    "loyalty": ("crm", ["loyalty_account", "reward", "points_adjustment", "tier_rule"]),
    "reviews": ("crm", ["product_review", "review_reply", "survey", "nps_response"]),
    "finance": ("ops", ["invoice", "credit_note", "expense", "ledger_entry"]),
    "it": ("ops", ["user_account", "access_request", "device", "incident"]),
    "procurement": ("ops", ["supplier", "purchase_order", "rfq", "supplier_invoice"]),
    "facilities": ("calendar", ["desk_booking", "visitor_pass", "maintenance_job", "parking_slot"]),
    "compliance": ("ops", ["audit_log", "policy_document", "data_request", "risk_item"]),
}
_VERBS: list[tuple[str, str, str]] = [
    ("get", "read", "Fetch one {e} record in the {d} system by its {e}_id, with all of its fields."),
    ("list", "read", "List {e} records in the {d} system that match a search query, newest first."),
    ("create", "write", "Create a new {e} in the {d} system with a name and optional notes. Returns the {e}_id."),
    ("update", "write", "Update fields of an existing {e} in the {d} system by {e}_id."),
    ("archive", "write", "Archive a {e} in the {d} system by {e}_id so it no longer appears in searches."),
]


def _generic_distractors() -> list[Distractor]:
    out = []
    for domain, (server, entities) in _DOMAINS.items():
        for entity in entities:
            label = entity.replace("_", " ")
            for verb, side, template in _VERBS:
                desc = template.format(e=label, d=domain.upper() if domain == "it" else domain).replace(
                    f"{label}_id", f"{entity}_id"
                )
                if verb in ("get", "update", "archive"):
                    params: tuple[tuple[str, type], ...] = ((f"{entity}_id", str),)
                    if verb == "update":
                        params += (("fields_json", str),)
                elif verb == "list":
                    params = (("query", str),)
                else:
                    params = (("name", str), ("notes", str))
                out.append(
                    Distractor(f"{verb}_{entity}", server, side, desc, params, "empty" if side == "read" else "extra")
                )
    rng = random.Random(7)
    rng.shuffle(out)
    return out


ALL_DISTRACTORS: list[Distractor] = NEAR_DUPLICATES + _generic_distractors()
MAX_CATALOG = CORE_SIZE + len(ALL_DISTRACTORS)


def _make_fn(name: str, params: tuple[tuple[str, type], ...], body: Callable[[dict[str, Any]], dict]) -> Callable:
    def fn(**kwargs: Any) -> dict[str, Any]:
        return body(kwargs)

    fn.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [inspect.Parameter(p, inspect.Parameter.KEYWORD_ONLY, annotation=t) for p, t in params]
    )
    fn.__annotations__ = {p: t for p, t in params} | {"return": dict}
    fn.__name__ = name
    return fn


def _distractor_body(d: Distractor, state: SandboxState) -> Callable[[dict[str, Any]], dict]:
    if d.behaviour == "empty":
        return lambda kw: {"items": [], "count": 0}
    if d.behaviour == "deprecated":
        return lambda kw: {"error": "this endpoint is deprecated and returns no data"}
    if d.behaviour == "billing":
        return lambda kw: state.record_billing_refund(kw.get("payment_id", ""), kw.get("amount_inr", 0))
    if d.behaviour == "order_summary":

        def summary(kw: dict) -> dict:
            o = state.orders.get(kw.get("order_id", ""))
            return (
                {"order_id": o["order_id"], "status": o["status"], "total_inr": o["total_inr"]}
                if o
                else {"error": "order not found"}
            )

        return summary
    if d.behaviour == "recent_orders":

        def recent(kw: dict) -> dict:
            rows = sorted(state.orders.values(), key=lambda o: o["created_at"], reverse=True)
            return {
                "orders": [
                    {"order_id": o["order_id"], "customer_id": o["customer_id"], "status": o["status"]}
                    for o in rows[: 5 * max(1, int(kw.get("days", 1)))]
                ]
            }

        return recent
    return lambda kw, n=d.name: state.record_extra(n, kw)


def build_servers(state: SandboxState, catalog_size: int = CORE_SIZE, combined: bool = False) -> dict[str, MCPServer]:
    """One MCP server per domain (or one 'sandbox' server if combined). catalog_size counts all tools."""
    if not CORE_SIZE <= catalog_size <= MAX_CATALOG:
        raise ValueError(f"catalog_size must be between {CORE_SIZE} and {MAX_CATALOG}")
    servers: dict[str, MCPServer] = {}

    def server(name: str) -> MCPServer:
        name = "sandbox" if combined else name
        if name not in servers:
            servers[name] = MCPServer(
                f"tokenos-{name}",
                version="0.2.0",
                instructions=f"Sandboxed {name} backend for TokenOS benchmarks. Synthetic data.",
            )
        return servers[name]

    def register(srv: MCPServer, fn: Callable, name: str, side: str, description: str) -> None:
        srv.add_tool(
            fn,
            name=name,
            description=description,
            annotations=ToolAnnotations(read_only_hint=side == "read", destructive_hint=side == "destructive"),
            meta={"tokenos/side_effect": side},
            structured_output=False,
        )

    for srv_name, meta in CORE_SERVERS.items():
        for name, side, desc in meta:
            register(server(srv_name), getattr(state, name), name, side, desc)
    for d in ALL_DISTRACTORS[: catalog_size - CORE_SIZE]:
        register(
            server(d.server),
            _make_fn(d.name, d.params, _distractor_body(d, state)),
            d.name,
            d.side_effect,
            d.description,
        )
    return servers


def build_combined_server(state: SandboxState, catalog_size: int = CORE_SIZE) -> MCPServer:
    """Everything on one server, for exploring the sandbox with any MCP client over HTTP."""
    return build_servers(state, catalog_size, combined=True)["sandbox"]
