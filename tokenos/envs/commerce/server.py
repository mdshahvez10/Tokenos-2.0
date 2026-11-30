"""Commerce sandbox exposed as an MCP server (MCP spec 2026-07-28, Python SDK v2).

`build_server(state)` builds the commerce server alone. Benchmark runs use
`tokenos.envs.catalog.build_servers`, which adds CRM, calendar and distractors.
`python -m tokenos.envs.commerce.server` serves the whole sandbox over streamable
HTTP (MCP_CATALOG_SIZE sets how many tools) for exploring with any MCP client.
"""

from __future__ import annotations

import os

from mcp.server import MCPServer
from mcp.types import ToolAnnotations

from tokenos.envs.commerce.state import CommerceState

# (name, side_effect, description). Descriptions are deliberately as verbose as
# real-world MCP tool descriptions, because schema cost is what TokenOS manages.
TOOL_META: list[tuple[str, str, str]] = [
    (
        "find_customer",
        "read",
        "Search the customer directory by email address or by full or partial name. Returns every "
        "matching customer record including the customer_id, name, email, loyalty tier, join date, "
        "default shipping address and marketing preferences. Use this first whenever a task refers to a "
        "customer by email or name rather than by customer_id.",
    ),
    (
        "get_customer",
        "read",
        "Fetch a single customer record by its customer_id. Returns profile fields, loyalty tier, the "
        "default shipping address and marketing preferences. Fails if the customer_id does not exist.",
    ),
    (
        "list_orders",
        "read",
        "List every order belonging to a customer, newest first by creation date. Each order includes its "
        "order_id, status (pending, processing, delivered, cancelled), creation and delivery dates, total, "
        "line items, shipping address, payment details, event timeline, refund state, coupon and notes.",
    ),
    (
        "get_order",
        "read",
        "Fetch the full record of one order by order_id, including status, dates, totals, line items, "
        "shipping address, payment, timeline, refund state, coupon and notes.",
    ),
    (
        "get_shipment_status",
        "read",
        "Return the current fulfilment status of an order and its delivery date if it has been delivered. "
        "Cheaper than get_order when only the shipping status is needed.",
    ),
    (
        "check_refund_eligibility",
        "read",
        "Check whether a delivered order can be refunded under the 30-day refund policy. Returns eligible "
        "true or false with a reason. When eligible it also returns an eligibility_token that refund_order "
        "requires. Orders that are not delivered, already refunded, or older than 30 days are ineligible.",
    ),
    (
        "refund_order",
        "write",
        "Issue a full refund for an eligible delivered order. Requires the order_id, a short human-readable "
        "reason, and the eligibility_token returned by check_refund_eligibility for the same order. Marks "
        "the order refunded and returns the refund_id and amount.",
    ),
    (
        "cancel_order",
        "destructive",
        "Cancel an order that has not shipped yet (status pending or processing). Delivered or cancelled "
        "orders cannot be cancelled. This cannot be undone.",
    ),
    (
        "update_shipping_address",
        "write",
        "Replace the shipping address on an order that has not shipped yet (status pending or processing). "
        "Requires the street line, city and postal code. The country is always IN.",
    ),
    (
        "find_product",
        "read",
        "Search the product catalogue by full or partial product name. Returns matching products with "
        "product_id, name, price, available stock, warehouse and specifications.",
    ),
    (
        "check_inventory",
        "read",
        "Return the units currently available for a product_id and the warehouse that holds them.",
    ),
    (
        "reserve_inventory",
        "write",
        "Reserve a quantity of a product for a customer so it cannot be sold to anyone else. Requires "
        "product_id, quantity and customer_id. Fails if stock is insufficient. Returns a reservation_id.",
    ),
    (
        "release_inventory",
        "write",
        "Release an active inventory reservation by reservation_id and return the units to stock.",
    ),
    (
        "create_order",
        "write",
        "Place a new order for a customer: one product_id and a quantity. The order is created in pending "
        "status at the catalogue price and ships to the customer's default address. Fails without stock.",
    ),
    (
        "apply_coupon",
        "write",
        "Apply a coupon code to a pending or processing order and recompute its total. Only one coupon per "
        "order. Supported codes include SAVE10 and WELCOME5.",
    ),
    (
        "add_order_note",
        "write",
        "Append a free-text internal note to an order, for example a summary of a customer call.",
    ),
]


def build_server(state: CommerceState) -> MCPServer:
    srv = MCPServer(
        "tokenos-commerce",
        version="0.1.0",
        instructions="Sandboxed commerce backend for TokenOS benchmarks. All data is synthetic.",
    )
    for name, side_effect, description in TOOL_META:
        srv.add_tool(
            getattr(state, name),
            name=name,
            description=description,
            annotations=ToolAnnotations(
                read_only_hint=side_effect == "read",
                destructive_hint=side_effect == "destructive",
            ),
            meta={"tokenos/side_effect": side_effect},
            structured_output=False,
        )
    return srv


def main() -> None:
    # Serve the whole v0.2 sandbox (all domains, optional distractors) on one MCP endpoint.
    from tokenos.envs.catalog import CORE_SIZE, build_combined_server
    from tokenos.envs.sandbox import SandboxState

    srv = build_combined_server(SandboxState(), int(os.getenv("MCP_CATALOG_SIZE", str(CORE_SIZE))))
    srv.run(
        "streamable-http",
        host=os.getenv("MCP_HOST", "0.0.0.0"),
        port=int(os.getenv("MCP_PORT", "8100")),
    )


if __name__ == "__main__":
    main()
