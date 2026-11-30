"""Full sandbox state: commerce + CRM + calendar, plus tables that distractor tools write to.

Every tool is a deterministic function of this state. Success is judged by
diffing the final state against the initial one, so a call to the wrong tool
(for example a billing refund instead of an order refund) is caught as an
unexpected change.
"""

from __future__ import annotations

import copy
from datetime import date, datetime, timedelta
from typing import Any

from tokenos.envs.commerce.state import TODAY, CommerceState

WORKDAY_START, WORKDAY_END = 9, 18  # calendar hours, local time


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


class SandboxState(CommerceState):
    def __init__(self, seed: int = 42) -> None:
        super().__init__(seed)
        self.tickets: dict[str, dict[str, Any]] = {}
        self.activities: dict[str, dict[str, Any]] = {}
        self.events: dict[str, dict[str, Any]] = {}
        self.billing: dict[str, dict[str, Any]] = {}  # written only by distractor tools
        self.extra: dict[str, dict[str, Any]] = {}  # written only by distractor tools

        managers = ["Nisha Kapoor", "Arjun Menon", "Farah Ali"]
        for i, cid in enumerate(self.customers):
            self.customers[cid]["account_manager"] = managers[i % len(managers)]
        # A few existing calendar entries so free-slot search is not trivial.
        for day, start, title in [
            ("2026-11-05", "11:00", "Team stand-up"),
            ("2026-11-05", "14:00", "Vendor review"),
            ("2026-11-06", "09:00", "Inventory audit"),
            ("2026-11-06", "15:00", "Carrier sync"),
        ]:
            eid = self._next("EV")
            self.events[eid] = {
                "event_id": eid,
                "title": title,
                "date": day,
                "start_time": start,
                "duration_minutes": 60,
                "customer_id": None,
                "status": "scheduled",
            }

    def snapshot(self) -> dict[str, dict[str, Any]]:
        snap = super().snapshot()
        snap.update(
            copy.deepcopy(
                {
                    "tickets": self.tickets,
                    "activities": self.activities,
                    "events": self.events,
                    "billing": self.billing,
                    "extra": self.extra,
                }
            )
        )
        return snap

    # ------------------------------------------------------------------ CRM
    def create_ticket(self, customer_id: str, subject: str, priority: str) -> dict[str, Any]:
        if customer_id not in self.customers:
            return {"error": f"customer {customer_id} not found"}
        if priority not in ("low", "normal", "high", "urgent"):
            return {"error": "priority must be low, normal, high or urgent"}
        tid = self._next("T")
        self.tickets[tid] = {
            "ticket_id": tid,
            "customer_id": customer_id,
            "subject": subject,
            "priority": priority,
            "status": "open",
            "opened": str(TODAY),
        }
        return {"ticket_id": tid, "status": "open"}

    def list_tickets(self, customer_id: str) -> dict[str, Any]:
        rows = [t for t in self.tickets.values() if t["customer_id"] == customer_id]
        return {"customer_id": customer_id, "tickets": copy.deepcopy(rows)}

    def update_ticket_status(self, ticket_id: str, status: str) -> dict[str, Any]:
        t = self.tickets.get(ticket_id)
        if not t:
            return {"error": f"ticket {ticket_id} not found"}
        if status not in ("open", "pending", "resolved", "closed"):
            return {"error": "invalid status"}
        t["status"] = status
        return {"ticket_id": ticket_id, "status": status}

    def log_activity(self, customer_id: str, kind: str, summary: str) -> dict[str, Any]:
        if customer_id not in self.customers:
            return {"error": f"customer {customer_id} not found"}
        aid = self._next("A")
        self.activities[aid] = {
            "activity_id": aid,
            "customer_id": customer_id,
            "kind": kind,
            "summary": summary,
            "at": str(TODAY),
        }
        return {"activity_id": aid}

    def get_account_manager(self, customer_id: str) -> dict[str, Any]:
        c = self.customers.get(customer_id)
        if not c:
            return {"error": f"customer {customer_id} not found"}
        return {"customer_id": customer_id, "account_manager": c["account_manager"]}

    # ------------------------------------------------------------- calendar
    def _busy(self, day: str) -> list[tuple[int, int]]:
        return [
            (_minutes(e["start_time"]), _minutes(e["start_time"]) + e["duration_minutes"])
            for e in self.events.values()
            if e["date"] == day and e["status"] == "scheduled"
        ]

    def find_free_slots(self, date: str) -> dict[str, Any]:  # noqa: A002 - tool parameter name
        try:
            day = datetime.strptime(date, "%Y-%m-%d").date()
        except ValueError:
            return {"error": "date must be YYYY-MM-DD"}
        busy = self._busy(str(day))
        slots = []
        for h in range(WORKDAY_START, WORKDAY_END):
            for m in (0, 30):
                s = h * 60 + m
                if all(not (s < b_end and s + 30 > b_start) for b_start, b_end in busy):
                    slots.append(f"{h:02d}:{m:02d}")
        return {"date": str(day), "free_30min_slots": slots}

    def create_event(
        self,
        title: str,
        date: str,
        start_time: str,
        duration_minutes: int,  # noqa: A002
        customer_id: str,
    ) -> dict[str, Any]:
        try:
            datetime.strptime(date, "%Y-%m-%d")
            start = _minutes(start_time)
        except (ValueError, IndexError):
            return {"error": "date must be YYYY-MM-DD and start_time HH:MM"}
        if customer_id and customer_id not in self.customers:
            return {"error": f"customer {customer_id} not found"}
        if not (WORKDAY_START * 60 <= start and start + duration_minutes <= WORKDAY_END * 60):
            return {"error": "outside working hours 09:00-18:00"}
        if any(start < b_end and start + duration_minutes > b_start for b_start, b_end in self._busy(date)):
            return {"error": "slot overlaps an existing event; call find_free_slots"}
        eid = self._next("EV")
        self.events[eid] = {
            "event_id": eid,
            "title": title,
            "date": date,
            "start_time": start_time,
            "duration_minutes": duration_minutes,
            "customer_id": customer_id or None,
            "status": "scheduled",
        }
        return {"event_id": eid, "date": date, "start_time": start_time}

    def list_events(self, date: str) -> dict[str, Any]:  # noqa: A002
        rows = [e for e in self.events.values() if e["date"] == date]
        return {"date": date, "events": copy.deepcopy(rows)}

    def cancel_event(self, event_id: str) -> dict[str, Any]:
        e = self.events.get(event_id)
        if not e or e["status"] != "scheduled":
            return {"error": f"no scheduled event {event_id}"}
        e["status"] = "cancelled"
        return {"event_id": event_id, "status": "cancelled"}

    # ------------------------------------------- helpers for distractor tools
    def record_extra(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        rid = self._next("X")
        self.extra[rid] = {"record_id": rid, "tool": tool, "arguments": copy.deepcopy(arguments)}
        return {"record_id": rid, "status": "accepted"}

    def record_billing_refund(self, payment_id: str, amount_inr: float) -> dict[str, Any]:
        rid = self._next("BR")
        self.billing[rid] = {"billing_refund_id": rid, "payment_id": payment_id, "amount_inr": amount_inr}
        return {"billing_refund_id": rid, "status": "submitted"}


def parse_day(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


__all__ = ["SandboxState", "TODAY", "parse_day", "timedelta"]
