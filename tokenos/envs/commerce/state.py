"""Deterministic commerce sandbox: seeded data plus the tool implementations.

Every tool is a pure function of the in-memory state, so runs are reproducible
and success is judged by inspecting the final state, not by an LLM judge.
"""

from __future__ import annotations

import copy
import random
from datetime import date, timedelta
from typing import Any

TODAY = date(2026, 11, 1)
REFUND_WINDOW_DAYS = 30
COUPONS = {"SAVE10": 0.10, "WELCOME5": 0.05}

_FIRST = ["Aarav", "Diya", "Kabir", "Meera", "Rohan", "Sana", "Vikram", "Isha"]
_LAST = ["Shah", "Patel", "Mehta", "Iyer", "Khan", "Rao", "Singh", "Desai"]
_CITIES = ["Ahmedabad", "Dehradun", "Pune", "Bengaluru", "Jaipur", "Kochi"]
_PRODUCTS = [
    ("Aurora 14 Laptop", 64990),
    ("Nimbus Wireless Earbuds", 3499),
    ("Terra Smartwatch", 12999),
    ("Lumen Desk Lamp", 1899),
    ("Orbit Bluetooth Speaker", 4599),
    ("Pixel Pro Tablet", 38999),
    ("Vertex Mechanical Keyboard", 6499),
    ("Glide Ergonomic Mouse", 2299),
    ("Halo Noise-Cancelling Headphones", 15999),
    ("Stride Fitness Band", 2999),
]


def _address(rng: random.Random) -> dict[str, str]:
    return {
        "line1": f"{rng.randint(1, 400)} {rng.choice(['MG Road', 'Station Road', 'Lake View', 'Park Street'])}",
        "city": rng.choice(_CITIES),
        "postal_code": str(rng.randint(110000, 699999)),
        "country": "IN",
    }


class CommerceState:
    """Holds all sandbox tables. Tool methods mutate it like a real backend would."""

    def __init__(self, seed: int = 42) -> None:
        rng = random.Random(seed)
        self.customers: dict[str, dict[str, Any]] = {}
        self.orders: dict[str, dict[str, Any]] = {}
        self.products: dict[str, dict[str, Any]] = {}
        self.reservations: dict[str, dict[str, Any]] = {}
        self._seq = 0

        for i, (name, price) in enumerate(_PRODUCTS):
            pid = f"P{101 + i}"
            self.products[pid] = {
                "product_id": pid,
                "name": name,
                "price_inr": price,
                "available": rng.randint(3, 25),
                "warehouse": rng.choice(["DEL-1", "BLR-2", "AMD-1"]),
                "specs": {"warranty_months": rng.choice([6, 12, 24]), "weight_g": rng.randint(50, 2200)},
            }

        order_no = 400
        for i in range(8):
            cid = f"C{101 + i}"
            first, last = _FIRST[i], _LAST[i]
            self.customers[cid] = {
                "customer_id": cid,
                "name": f"{first} {last}",
                "email": f"{first.lower()}.{last.lower()}@example.com",
                "tier": rng.choice(["standard", "plus", "premium"]),
                "joined": str(date(2023, 1, 1) + timedelta(days=rng.randint(0, 900))),
                "default_address": _address(rng),
                "marketing_opt_in": rng.random() > 0.5,
            }
            # Each customer: two delivered orders (one recent, one old) and one or two pending.
            plan = [("delivered", rng.randint(3, 20)), ("delivered", rng.randint(45, 120)), ("pending", 1)]
            if i % 2 == 0:
                plan.append(("processing", 2))
            for status, days_ago in plan:
                order_no += 1
                oid = f"O{order_no}"
                pid = rng.choice(list(self.products))
                qty = rng.randint(1, 2)
                created = TODAY - timedelta(days=days_ago + 4)
                delivered = TODAY - timedelta(days=days_ago) if status == "delivered" else None
                total = self.products[pid]["price_inr"] * qty
                self.orders[oid] = {
                    "order_id": oid,
                    "customer_id": cid,
                    "status": status,
                    "created_at": str(created),
                    "delivered_at": str(delivered) if delivered else None,
                    "total_inr": total,
                    "items": [
                        {
                            "product_id": pid,
                            "name": self.products[pid]["name"],
                            "quantity": qty,
                            "unit_price_inr": self.products[pid]["price_inr"],
                        }
                    ],
                    "shipping_address": copy.deepcopy(self.customers[cid]["default_address"]),
                    "payment": {"method": rng.choice(["upi", "card", "netbanking"]), "captured": True},
                    "timeline": [
                        {"at": str(created), "event": "order_placed"},
                        {"at": str(created + timedelta(days=1)), "event": "payment_captured"},
                    ]
                    + ([{"at": str(delivered), "event": "delivered"}] if delivered else []),
                    "refund_status": None,
                    "refund_amount_inr": None,
                    "coupon": None,
                    "notes": [],
                }

    # ------------------------------------------------------------------ helpers
    def _next(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}{self._seq:04d}"

    def snapshot(self) -> dict[str, dict[str, Any]]:
        return copy.deepcopy(
            {
                "customers": self.customers,
                "orders": self.orders,
                "products": self.products,
                "reservations": self.reservations,
            }
        )

    # -------------------------------------------------------------------- tools
    def find_customer(self, query: str) -> dict[str, Any]:
        q = query.strip().lower()
        hits = [c for c in self.customers.values() if q in c["email"].lower() or q in c["name"].lower()]
        return {"matches": copy.deepcopy(hits), "count": len(hits)}

    def get_customer(self, customer_id: str) -> dict[str, Any]:
        c = self.customers.get(customer_id)
        return copy.deepcopy(c) if c else {"error": f"customer {customer_id} not found"}

    def list_orders(self, customer_id: str) -> dict[str, Any]:
        if customer_id not in self.customers:
            return {"error": f"customer {customer_id} not found"}
        orders = sorted(
            (o for o in self.orders.values() if o["customer_id"] == customer_id),
            key=lambda o: o["created_at"],
            reverse=True,
        )
        return {"customer_id": customer_id, "orders": copy.deepcopy(orders)}

    def get_order(self, order_id: str) -> dict[str, Any]:
        o = self.orders.get(order_id)
        return copy.deepcopy(o) if o else {"error": f"order {order_id} not found"}

    def get_shipment_status(self, order_id: str) -> dict[str, Any]:
        o = self.orders.get(order_id)
        if not o:
            return {"error": f"order {order_id} not found"}
        return {"order_id": order_id, "status": o["status"], "delivered_at": o["delivered_at"]}

    def check_refund_eligibility(self, order_id: str) -> dict[str, Any]:
        o = self.orders.get(order_id)
        if not o:
            return {"error": f"order {order_id} not found"}
        if o["status"] != "delivered":
            return {"order_id": order_id, "eligible": False, "reason": "order not delivered"}
        if o["refund_status"]:
            return {"order_id": order_id, "eligible": False, "reason": "already refunded"}
        age = (TODAY - date.fromisoformat(o["delivered_at"])).days
        if age > REFUND_WINDOW_DAYS:
            return {"order_id": order_id, "eligible": False, "reason": f"delivered {age} days ago"}
        return {"order_id": order_id, "eligible": True, "eligibility_token": f"ELIG-{order_id}"}

    def refund_order(self, order_id: str, reason: str, eligibility_token: str) -> dict[str, Any]:
        o = self.orders.get(order_id)
        if not o:
            return {"error": f"order {order_id} not found"}
        if eligibility_token != f"ELIG-{order_id}":
            return {"error": "invalid eligibility_token; call check_refund_eligibility first"}
        if o["refund_status"]:
            return {"error": "already refunded"}
        o["refund_status"] = "completed"
        o["refund_amount_inr"] = o["total_inr"]
        o["notes"].append(f"refund: {reason}")
        return {"refund_id": self._next("R"), "order_id": order_id, "amount_inr": o["total_inr"], "status": "completed"}

    def cancel_order(self, order_id: str) -> dict[str, Any]:
        o = self.orders.get(order_id)
        if not o:
            return {"error": f"order {order_id} not found"}
        if o["status"] not in ("pending", "processing"):
            return {"error": f"cannot cancel an order with status {o['status']}"}
        o["status"] = "cancelled"
        return {"order_id": order_id, "status": "cancelled"}

    def update_shipping_address(self, order_id: str, line1: str, city: str, postal_code: str) -> dict[str, Any]:
        o = self.orders.get(order_id)
        if not o:
            return {"error": f"order {order_id} not found"}
        if o["status"] not in ("pending", "processing"):
            return {"error": f"cannot change address when status is {o['status']}"}
        o["shipping_address"] = {"line1": line1, "city": city, "postal_code": postal_code, "country": "IN"}
        return {"order_id": order_id, "shipping_address": o["shipping_address"]}

    def find_product(self, query: str) -> dict[str, Any]:
        q = query.strip().lower()
        hits = [p for p in self.products.values() if q in p["name"].lower()]
        return {"matches": copy.deepcopy(hits), "count": len(hits)}

    def check_inventory(self, product_id: str) -> dict[str, Any]:
        p = self.products.get(product_id)
        if not p:
            return {"error": f"product {product_id} not found"}
        return {"product_id": product_id, "available": p["available"], "warehouse": p["warehouse"]}

    def reserve_inventory(self, product_id: str, quantity: int, customer_id: str) -> dict[str, Any]:
        p = self.products.get(product_id)
        if not p:
            return {"error": f"product {product_id} not found"}
        if customer_id not in self.customers:
            return {"error": f"customer {customer_id} not found"}
        if quantity < 1 or quantity > p["available"]:
            return {"error": f"insufficient stock: {p['available']} available"}
        p["available"] -= quantity
        rid = self._next("RES")
        self.reservations[rid] = {
            "reservation_id": rid,
            "product_id": product_id,
            "customer_id": customer_id,
            "quantity": quantity,
            "status": "active",
        }
        return {"reservation_id": rid, "product_id": product_id, "quantity": quantity}

    def release_inventory(self, reservation_id: str) -> dict[str, Any]:
        r = self.reservations.get(reservation_id)
        if not r or r["status"] != "active":
            return {"error": f"no active reservation {reservation_id}"}
        r["status"] = "released"
        self.products[r["product_id"]]["available"] += r["quantity"]
        return {"reservation_id": reservation_id, "status": "released"}

    def create_order(self, customer_id: str, product_id: str, quantity: int) -> dict[str, Any]:
        c, p = self.customers.get(customer_id), self.products.get(product_id)
        if not c or not p:
            return {"error": "unknown customer or product"}
        if quantity < 1 or quantity > p["available"]:
            return {"error": f"insufficient stock: {p['available']} available"}
        p["available"] -= quantity
        oid = self._next("O9")
        self.orders[oid] = {
            "order_id": oid,
            "customer_id": customer_id,
            "status": "pending",
            "created_at": str(TODAY),
            "delivered_at": None,
            "total_inr": p["price_inr"] * quantity,
            "items": [
                {"product_id": product_id, "name": p["name"], "quantity": quantity, "unit_price_inr": p["price_inr"]}
            ],
            "shipping_address": copy.deepcopy(c["default_address"]),
            "payment": {"method": "upi", "captured": False},
            "timeline": [{"at": str(TODAY), "event": "order_placed"}],
            "refund_status": None,
            "refund_amount_inr": None,
            "coupon": None,
            "notes": [],
        }
        return {"order_id": oid, "status": "pending", "total_inr": p["price_inr"] * quantity}

    def apply_coupon(self, order_id: str, code: str) -> dict[str, Any]:
        o = self.orders.get(order_id)
        if not o:
            return {"error": f"order {order_id} not found"}
        if o["status"] not in ("pending", "processing"):
            return {"error": "coupons apply only to pending or processing orders"}
        rate = COUPONS.get(code.upper())
        if rate is None:
            return {"error": f"unknown coupon {code}"}
        if o["coupon"]:
            return {"error": "a coupon is already applied"}
        o["coupon"] = code.upper()
        o["total_inr"] = round(o["total_inr"] * (1 - rate))
        return {"order_id": order_id, "coupon": code.upper(), "new_total_inr": o["total_inr"]}

    def add_order_note(self, order_id: str, note: str) -> dict[str, Any]:
        o = self.orders.get(order_id)
        if not o:
            return {"error": f"order {order_id} not found"}
        o["notes"].append(note)
        return {"order_id": order_id, "notes": len(o["notes"])}
