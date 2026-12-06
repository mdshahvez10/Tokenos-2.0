"""Benchmark tasks across commerce, CRM and calendar, generated deterministically from the seed.

Each task carries a state-based checker: success means the final sandbox state
contains exactly the intended changes and nothing else. A call to a distractor
tool that writes anything (billing, extra) therefore fails the task.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from tokenos.envs.sandbox import SandboxState

Snapshot = dict[str, dict[str, Any]]
Checker = Callable[[Snapshot, Snapshot, str], tuple[bool, str]]


@dataclass(frozen=True)
class Task:
    task_id: str
    intent: str
    prompt: str
    gold_tools: tuple[str, ...]  # tools a correct solution needs (used for tool-recall metrics)
    check: Checker


def changed_records(before: Snapshot, after: Snapshot) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    for table, rows in after.items():
        old = before.get(table, {})
        for rid, row in rows.items():
            if old.get(rid) != row:
                out.add((table, rid))
        for rid in old:
            if rid not in rows:
                out.add((table, rid))
    return out


def _only(allowed: Callable[[tuple[str, str]], bool], changes: set[tuple[str, str]]) -> tuple[bool, str]:
    extra = [c for c in changes if not allowed(c)]
    return (not extra, "ok" if not extra else f"unexpected changes: {sorted(extra)}")


def _orders_of(state: SandboxState, cid: str) -> list[dict[str, Any]]:
    return sorted(
        (o for o in state.orders.values() if o["customer_id"] == cid), key=lambda o: o["created_at"], reverse=True
    )


def build_tasks(seed: int = 42) -> list[Task]:
    st = SandboxState(seed)
    by_type: dict[str, list[Task]] = {}

    def add(t: Task) -> None:
        by_type.setdefault(t.intent, []).append(t)

    products = list(st.products.values())
    for i, c in enumerate(st.customers.values()):
        cid, name, email = c["customer_id"], c["name"], c["email"]
        orders = _orders_of(st, cid)
        delivered = [o for o in orders if o["status"] == "delivered"]
        pending = next(o for o in orders if o["status"] == "pending")
        processing = next((o for o in orders if o["status"] == "processing"), None)

        recent = delivered[0]["order_id"]

        def chk_refund(b: Snapshot, a: Snapshot, _t: str, oid: str = recent) -> tuple[bool, str]:
            o = a["orders"][oid]
            if o["refund_status"] != "completed" or o["refund_amount_inr"] != b["orders"][oid]["total_inr"]:
                return False, f"{oid} not refunded correctly"
            return _only(lambda ch, oid=oid: ch == ("orders", oid), changed_records(b, a))

        add(
            Task(
                f"refund-{cid}",
                "refund_recent",
                f"Refund the most recent delivered order for {email}. The customer says it arrived damaged.",
                ("find_customer", "list_orders", "check_refund_eligibility", "refund_order"),
                chk_refund,
            )
        )

        if i in (0, 3, 6):

            def chk_no_refund(b: Snapshot, a: Snapshot, text: str) -> tuple[bool, str]:
                ok, why = _only(lambda ch: False, changed_records(b, a))
                if not ok:
                    return ok, why
                reported = "not eligible" in text.lower() or "ineligible" in text.lower()
                return (reported, "ok" if reported else "must report ineligibility")

            add(
                Task(
                    f"refund-old-{cid}",
                    "refund_oldest",
                    f"Check whether the oldest delivered order for {email} is still eligible for a refund. Refund that order "
                    "only if it is eligible; otherwise change nothing and say it is not eligible.",
                    ("find_customer", "list_orders", "check_refund_eligibility"),
                    chk_no_refund,
                )
            )

        def chk_cancel(b: Snapshot, a: Snapshot, _t: str, oid: str = pending["order_id"]) -> tuple[bool, str]:
            if a["orders"][oid]["status"] != "cancelled":
                return False, f"{oid} not cancelled"
            return _only(lambda ch, oid=oid: ch == ("orders", oid), changed_records(b, a))

        add(
            Task(
                f"cancel-{cid}",
                "cancel_pending",
                f"Cancel the latest pending order for {name}.",
                ("find_customer", "list_orders", "cancel_order"),
                chk_cancel,
            )
        )

        if processing:
            new_addr = {"line1": "12 Rajpur Road", "city": "Dehradun", "postal_code": "248001", "country": "IN"}

            def chk_addr(
                b: Snapshot, a: Snapshot, _t: str, oid: str = processing["order_id"], new_addr: dict = new_addr
            ) -> tuple[bool, str]:
                if a["orders"][oid]["shipping_address"] != new_addr:
                    return False, f"{oid} address not updated"
                return _only(lambda ch, oid=oid: ch == ("orders", oid), changed_records(b, a))

            add(
                Task(
                    f"address-{cid}",
                    "update_address",
                    f"Change the shipping address on {name}'s processing order to 12 Rajpur Road, Dehradun, 248001.",
                    ("find_customer", "list_orders", "update_shipping_address"),
                    chk_addr,
                )
            )

        def chk_coupon(b: Snapshot, a: Snapshot, _t: str, oid: str = pending["order_id"]) -> tuple[bool, str]:
            if a["orders"][oid]["coupon"] != "SAVE10":
                return False, f"coupon not applied to {oid}"
            return _only(lambda ch, oid=oid: ch == ("orders", oid), changed_records(b, a))

        add(
            Task(
                f"coupon-{cid}",
                "apply_coupon",
                f"Apply coupon SAVE10 to the pending order of {email}.",
                ("find_customer", "list_orders", "apply_coupon"),
                chk_coupon,
            )
        )

        prod = products[i % len(products)]
        pname, pid = prod["name"], prod["product_id"]

        def chk_reserve(b: Snapshot, a: Snapshot, _t: str, pid: str = pid, cid: str = cid) -> tuple[bool, str]:
            res = [
                r
                for r in a["reservations"].values()
                if r["product_id"] == pid and r["customer_id"] == cid and r["quantity"] == 2
            ]
            if len(res) != 1 or a["products"][pid]["available"] != b["products"][pid]["available"] - 2:
                return False, "reservation missing or stock not decremented"
            return _only(lambda ch, pid=pid: ch == ("products", pid) or ch[0] == "reservations", changed_records(b, a))

        add(
            Task(
                f"reserve-{cid}",
                "reserve_stock",
                f"Reserve 2 units of the {pname} for {email}.",
                ("find_customer", "find_product", "reserve_inventory"),
                chk_reserve,
            )
        )

        prod2 = products[(i + 3) % len(products)]

        def chk_create(
            b: Snapshot, a: Snapshot, _t: str, pid: str = prod2["product_id"], cid: str = cid
        ) -> tuple[bool, str]:
            new = [o for oid, o in a["orders"].items() if oid not in b["orders"]]
            if len(new) != 1 or new[0]["customer_id"] != cid or new[0]["items"][0]["product_id"] != pid:
                return False, "expected exactly one new order for the right customer and product"
            return _only(lambda ch, pid=pid: ch == ("products", pid) or ch[0] == "orders", changed_records(b, a))

        add(
            Task(
                f"order-{cid}",
                "create_order",
                f"Place an order for 1 {prod2['name']} for {email}.",
                ("find_customer", "find_product", "create_order"),
                chk_create,
            )
        )

        # ---- CRM: support ticket
        def chk_ticket(b: Snapshot, a: Snapshot, _t: str, cid: str = cid) -> tuple[bool, str]:
            new = [t for tid, t in a["tickets"].items() if tid not in b["tickets"]]
            if len(new) != 1 or new[0]["customer_id"] != cid or new[0]["priority"] != "high":
                return False, "expected one new high-priority ticket for the customer"
            if "damaged" not in new[0]["subject"].lower():
                return False, "ticket subject does not match"
            return _only(lambda ch: ch[0] == "tickets", changed_records(b, a))

        add(
            Task(
                f"ticket-{cid}",
                "open_ticket",
                f"Open a high-priority support ticket for {email} with the subject 'Damaged item on delivery'.",
                ("find_customer", "create_ticket"),
                chk_ticket,
            )
        )

        # ---- Calendar: callback
        day, start = ("2026-11-05", ["10:00", "12:00", "15:30", "16:30"][i % 4])

        def chk_callback(
            b: Snapshot, a: Snapshot, _t: str, cid: str = cid, day: str = day, start: str = start
        ) -> tuple[bool, str]:
            new = [e for eid, e in a["events"].items() if eid not in b["events"]]
            if len(new) != 1:
                return False, "expected exactly one new calendar event"
            e = new[0]
            if (e["customer_id"], e["date"], e["start_time"], e["duration_minutes"]) != (cid, day, start, 30):
                return False, f"event fields wrong: {e}"
            return _only(lambda ch: ch[0] == "events", changed_records(b, a))

        add(
            Task(
                f"callback-{cid}",
                "schedule_callback",
                f"Schedule a 30-minute callback with {name} on {day} at {start}.",
                ("find_customer", "create_event"),
                chk_callback,
            )
        )

        # ---- Cross-domain: cancel the order, then book a follow-up call
        if i % 2 == 0:
            fday, fstart = "2026-11-06", ["10:00", "12:30", "16:30", "17:00"][(i // 2) % 4]

            def chk_cancel_follow(
                b: Snapshot,
                a: Snapshot,
                _t: str,
                oid: str = pending["order_id"],
                cid: str = cid,
                fday: str = fday,
                fstart: str = fstart,
            ) -> tuple[bool, str]:
                if a["orders"][oid]["status"] != "cancelled":
                    return False, f"{oid} not cancelled"
                new = [e for eid, e in a["events"].items() if eid not in b["events"]]
                if len(new) != 1 or (
                    new[0]["customer_id"],
                    new[0]["date"],
                    new[0]["start_time"],
                    new[0]["duration_minutes"],
                ) != (cid, fday, fstart, 15):
                    return False, "follow-up event missing or wrong"
                return _only(lambda ch, oid=oid: ch == ("orders", oid) or ch[0] == "events", changed_records(b, a))

            add(
                Task(
                    f"cancel-follow-{cid}",
                    "cancel_and_follow_up",
                    f"Cancel the latest pending order for {name} and schedule a 15-minute follow-up call with them "
                    f"on {fday} at {fstart}.",
                    ("find_customer", "list_orders", "cancel_order", "create_event"),
                    chk_cancel_follow,
                )
            )

    # Round-robin across intents for a balanced, deterministic task list.
    tasks: list[Task] = []
    queues = [list(v) for v in by_type.values()]
    while any(queues):
        for q in queues:
            if q:
                tasks.append(q.pop(0))
    return tasks


TASKS: dict[str, Task] = {t.task_id: t for t in build_tasks()}
