"""Generate realistic synthetic airline orders (with history) in the canonical format.

    airline-synth --n 1000 --out data/synthetic/orders.jsonl

Useful to exercise the whole pipeline before real data is mapped, for unit tests, and to
augment a small real dataset. Every generated order is internally consistent (references,
prices, payments, tickets, chronological history), which tests check via validate_order.
All people and contact details are fictitious; carrier codes are placeholders.
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .schema import computed_total, is_active, r2

CARRIERS = {"XA": "901", "XB": "902", "XC": "903"}
AIRPORTS = [
    "LHR",
    "JFK",
    "CDG",
    "FRA",
    "DXB",
    "SIN",
    "AMS",
    "MAD",
    "BCN",
    "FCO",
    "IST",
    "DOH",
    "HND",
    "SYD",
    "LAX",
    "ORD",
    "YYZ",
    "BOM",
    "DEL",
    "COK",
    "BLR",
    "GRU",
    "JNB",
    "ZRH",
    "MUC",
    "CPH",
]
HUBS = ["FRA", "DXB", "DOH", "IST", "AMS", "SIN", "MUC"]
CABIN_BASE = {"ECONOMY": 220, "PREMIUM_ECONOMY": 520, "BUSINESS": 1600, "FIRST": 3800}
CABIN_WEIGHTS = [70, 12, 15, 3]
PTC_FACTOR = {"ADT": 1.0, "CHD": 0.75, "INF": 0.1}
FLIGHT_TAXES = ["YQ", "YR", "GB", "UB", "US", "XF", "AY", "FR", "QX", "DE", "RA", "IN", "K3"]
ANCILLARY_PRICES = {
    "SEAT": (9, 65),
    "BAG": (25, 95),
    "MEAL": (10, 35),
    "LOUNGE": (30, 65),
    "WIFI": (6, 25),
    "PRIORITY": (10, 30),
}
CHANNELS = ["WEB", "APP", "NDC_AGENCY", "CALL_CENTER", "AIRPORT"]
PAYMENT_METHODS = ["CARD", "CARD", "CARD", "WALLET", "BANK_TRANSFER", "VOUCHER", "AGENCY_CREDIT"]
CURRENCIES = ["EUR", "USD", "GBP", "INR", "AED"]
GIVEN = [
    "Asha",
    "Ben",
    "Chloe",
    "Dev",
    "Elena",
    "Farid",
    "Grace",
    "Hiro",
    "Isla",
    "Jonas",
    "Kavya",
    "Liam",
    "Maya",
    "Nikhil",
    "Olivia",
    "Pedro",
    "Rhea",
    "Sven",
    "Tara",
    "Yusuf",
]
SURNAMES = [
    "Anand",
    "Becker",
    "Chen",
    "Duarte",
    "Evans",
    "Fontaine",
    "Gupta",
    "Hansen",
    "Ito",
    "Jacob",
    "Khan",
    "Lopez",
    "Muller",
    "Nair",
    "Ortiz",
    "Petrov",
    "Rossi",
]
FMT = "%Y-%m-%dT%H:%M:%S"


def _ts(dt: datetime) -> str:
    return dt.strftime(FMT)


class OrderSynth:
    def __init__(self, rng: random.Random, index: int):
        self.rng = rng
        self.index = index
        self.counters: dict[str, int] = {}

    def next_id(self, prefix: str) -> str:
        self.counters[prefix] = self.counters.get(prefix, 0) + 1
        return f"{prefix}{self.counters[prefix]}"

    # ------------------------------------------------------------ building blocks

    def price(self, base: float, tax_codes: list[str], tax_range=(0.02, 0.12)) -> dict[str, Any]:
        base = r2(base)
        taxes = [
            {"code": c, "amount": r2(base * self.rng.uniform(*tax_range) + 1)} for c in tax_codes
        ]
        return {"base": base, "taxes": taxes, "total": r2(base + sum(t["amount"] for t in taxes))}

    def doc_number(self) -> str:
        return CARRIERS[self.order["owner"]] + str(self.rng.randint(10**9, 10**10 - 1))

    def event(
        self,
        ts: datetime,
        etype: str,
        description: str,
        actor: str = "CUSTOMER",
        item_ids: list[str] | None = None,
        amount: float | None = None,
    ) -> None:
        evt = {
            "event_id": self.next_id("EVT"),
            "timestamp": _ts(ts),
            "type": etype,
            "actor": actor,
            "channel": self.order["channel"],
            "description": description,
            "item_ids": item_ids or [],
        }
        if amount is not None:
            evt["amount"] = r2(amount)
        self.order["history"].append(evt)

    def pay(
        self,
        ts: datetime,
        amount: float,
        ptype: str = "PAYMENT",
        status: str = "SUCCESS",
        method: str | None = None,
    ) -> dict[str, Any]:
        payment = {
            "payment_id": self.next_id("PAY"),
            "type": ptype,
            "method": method or self.method,
            "amount": r2(amount),
            "status": status,
            "timestamp": _ts(ts),
        }
        self.order["payments"].append(payment)
        return payment

    def issue(self, ts: datetime, dtype: str, pax_id: str, item_ids: list[str]) -> dict[str, Any]:
        doc = {
            "doc_id": self.doc_number(),
            "type": dtype,
            "pax_id": pax_id,
            "item_ids": item_ids,
            "status": "ISSUED",
            "issued_at": _ts(ts),
        }
        self.order["documents"].append(doc)
        return doc

    def add_ancillary(self, kind: str, pax_id: str, segment_ids: list[str]) -> dict[str, Any]:
        lo, hi = ANCILLARY_PRICES[kind]
        if kind == "SEAT":
            seat = f"{self.rng.randint(1, 45)}{self.rng.choice('ABCDEFHJK')}"
            desc = f"Seat {seat}"
        elif kind == "BAG":
            desc = f"{self.rng.choice([1, 1, 2])}x {self.rng.choice([20, 23, 32])}kg checked bag"
        else:
            desc = {
                "MEAL": "Pre-ordered meal",
                "LOUNGE": "Lounge access",
                "WIFI": "Wi-Fi pass",
                "PRIORITY": "Priority boarding",
            }[kind]
        vat = [self.rng.choice(["VAT", "GST"])] if self.rng.random() < 0.4 else []
        item = {
            "item_id": self.next_id("ITEM"),
            "type": kind,
            "status": "ACTIVE",
            "price": self.price(self.rng.uniform(lo, hi), vat, (0.05, 0.2)),
            "services": [
                {
                    "service_id": self.next_id("SRV"),
                    "pax_id": pax_id,
                    "segment_ids": segment_ids,
                    "status": "CONFIRMED",
                    "description": desc,
                }
            ],
        }
        self.order["order_items"].append(item)
        return item

    def segment_fits(self, idx: int, new_dep: datetime, new_arr: datetime) -> bool:
        segs = self.order["segments"]
        if idx > 0 and new_dep < datetime.fromisoformat(segs[idx - 1]["arrival"]) + timedelta(
            hours=1
        ):
            return False
        if idx + 1 < len(segs) and datetime.fromisoformat(segs[idx + 1]["departure"]) < (
            new_arr + timedelta(hours=1)
        ):
            return False
        return True

    # ------------------------------------------------------------ order construction

    def build(self) -> dict[str, Any]:
        rng = self.rng
        owner = rng.choice(list(CARRIERS))
        created = datetime(2025, 1, 1) + timedelta(
            days=rng.randint(0, 600), minutes=rng.randint(0, 1439)
        )
        self.method = rng.choice(PAYMENT_METHODS)
        self.order: dict[str, Any] = {
            "order_id": f"{owner}{rng.randint(100000, 999999)}{self.index % 100:02d}",
            "owner": owner,
            "status": "ACTIVE",
            "created_at": _ts(created),
            "channel": rng.choice(CHANNELS),
            "currency": rng.choice(CURRENCIES),
            "total_amount": 0.0,
            "passengers": [],
            "segments": [],
            "order_items": [],
            "payments": [],
            "documents": [],
            "history": [],
        }
        o = self.order
        self._passengers()
        self._itinerary(created)
        cabin = rng.choices(list(CABIN_BASE), CABIN_WEIGHTS)[0]
        for s in o["segments"]:
            s["cabin"] = cabin
        all_segs = [s["segment_id"] for s in o["segments"]]

        # One FLIGHT item per passenger, one service per passenger per segment.
        fare = CABIN_BASE[cabin] * len(all_segs) * rng.uniform(0.6, 1.8)
        taxes = rng.sample(FLIGHT_TAXES, rng.randint(2, 4))
        for pax in o["passengers"]:
            o["order_items"].append(
                {
                    "item_id": self.next_id("ITEM"),
                    "type": "FLIGHT",
                    "status": "ACTIVE",
                    "fare_basis": cabin[0]
                    + rng.choice(["LOW", "FLX", "STD", "SAV"])
                    + str(rng.randint(1, 9)),
                    "price": self.price(fare * PTC_FACTOR[pax["ptc"]], taxes),
                    "services": [
                        {
                            "service_id": self.next_id("SRV"),
                            "pax_id": pax["pax_id"],
                            "segment_ids": [sid],
                            "status": "CONFIRMED",
                            "description": "Flight",
                        }
                        for sid in all_segs
                    ],
                }
            )
        for pax in o["passengers"]:
            if pax["ptc"] == "INF":
                continue
            for sid in all_segs:
                if rng.random() < 0.35:
                    self.add_ancillary("SEAT", pax["pax_id"], [sid])
            if rng.random() < 0.4:
                self.add_ancillary("BAG", pax["pax_id"], all_segs)
            if rng.random() < 0.1:
                self.add_ancillary(rng.choice(["MEAL", "PRIORITY"]), pax["pax_id"], all_segs)

        initial_total = computed_total(o)
        n_pax, n_seg = len(o["passengers"]), len(all_segs)
        self.event(
            created,
            "ORDER_CREATED",
            f"Order created with {n_pax} passenger(s), {n_seg} segment(s) and "
            f"{len(o['order_items'])} order item(s)",
            item_ids=[i["item_id"] for i in o["order_items"]],
            amount=initial_total,
        )
        t = created + timedelta(minutes=rng.randint(1, 5))
        pending = rng.random() < 0.05
        self.pay(t, initial_total, status="PENDING" if pending else "SUCCESS")
        self.event(
            t,
            "PAYMENT",
            "Payment "
            + (
                "initiated, awaiting confirmation"
                if pending
                else f"of {initial_total:.2f} {o['currency']} received"
            ),
            amount=initial_total,
        )
        if not pending:
            t += timedelta(minutes=rng.randint(1, 10))
            self._issue_documents(t, o["order_items"])
            self._post_booking_events(t, created)

        o["total_amount"] = computed_total(o)
        return o

    def _passengers(self) -> None:
        rng = self.rng
        n_adt = rng.choices([1, 2, 3, 4], [45, 35, 12, 8])[0]
        n_chd = rng.choices([0, 1, 2], [75, 15, 10])[0]
        n_inf = 1 if rng.random() < 0.08 else 0
        surname = rng.choice(SURNAMES)
        ptcs = ["ADT"] * n_adt + ["CHD"] * n_chd + ["INF"] * n_inf
        given_names = rng.sample(GIVEN, len(ptcs))
        for i, (ptc, given) in enumerate(zip(ptcs, given_names, strict=True), start=1):
            age = {"ADT": rng.randint(18, 75), "CHD": rng.randint(2, 11), "INF": 1}[ptc]
            pax = {
                "pax_id": f"PAX{i}",
                "ptc": ptc,
                "given_name": given,
                "surname": surname
                if (ptc != "ADT" or rng.random() < 0.6)
                else rng.choice(SURNAMES),
                "birth_date": f"{2025 - age}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
            }
            if i == 1:
                pax["email"] = f"{given.lower()}.{pax['surname'].lower()}@example.com"
                pax["phone"] = f"+1555{rng.randint(1000000, 9999999)}"
                if rng.random() < 0.4:
                    pax["loyalty_number"] = f"{rng.randint(10**8, 10**9 - 1)}"
            self.order["passengers"].append(pax)

    def _itinerary(self, created: datetime) -> None:
        rng = self.rng
        origin, dest = rng.sample(AIRPORTS, 2)
        hub = (
            rng.choice([h for h in HUBS if h not in (origin, dest)])
            if rng.random() < 0.35
            else None
        )
        outbound = [(origin, hub), (hub, dest)] if hub else [(origin, dest)]
        legs = list(outbound)
        if rng.random() < 0.55:  # return trip
            legs += [(b, a) for a, b in reversed(outbound)]
        dep = created + timedelta(days=rng.randint(3, 200))
        dep = dep.replace(hour=rng.randint(6, 22), minute=rng.choice([0, 15, 30, 45]), second=0)
        arr = dep
        for i, (a, b) in enumerate(legs):
            if i == len(outbound):  # stay at destination before returning
                dep = arr + timedelta(days=rng.randint(2, 21), hours=rng.randint(-6, 6))
            elif i > 0:
                dep = arr + timedelta(minutes=rng.randint(70, 300))
            arr = dep + timedelta(minutes=rng.randint(60, 14 * 60))
            self.order["segments"].append(
                {
                    "segment_id": self.next_id("SEG"),
                    "carrier": self.order["owner"],
                    "flight_number": str(rng.randint(10, 2999)),
                    "origin": a,
                    "destination": b,
                    "departure": _ts(dep),
                    "arrival": _ts(arr),
                    "status": "CONFIRMED",
                }
            )

    def _issue_documents(self, t: datetime, items: list[dict[str, Any]]) -> datetime:
        for item in items:
            pax_id = item["services"][0]["pax_id"]
            dtype = "TICKET" if item["type"] == "FLIGHT" else "EMD"
            doc = self.issue(t, dtype, pax_id, [item["item_id"]])
            self.event(
                t,
                "DOCUMENT_ISSUED",
                f"{dtype} {doc['doc_id']} issued",
                actor="SYSTEM",
                item_ids=[item["item_id"]],
            )
        return t

    # ------------------------------------------------------------ servicing after booking

    def _post_booking_events(self, t: datetime, created: datetime) -> None:
        rng = self.rng
        o = self.order
        first_dep = datetime.fromisoformat(o["segments"][0]["departure"])
        window_end = first_dep - timedelta(days=1)
        n_events = rng.choices([0, 1, 2, 3], [35, 35, 20, 10])[0]
        actions = [
            "add_ancillary",
            "cancel_ancillary",
            "schedule_change",
            "pax_update",
            "flight_change",
        ]
        for _ in range(n_events):
            if (window_end - t).total_seconds() < 3 * 3600:
                break
            t = t + (window_end - t) * rng.uniform(0.05, 0.5)
            getattr(self, "_" + rng.choice(actions))(t)
            t += timedelta(minutes=10)
        if rng.random() < 0.1 and (window_end - t).total_seconds() > 3 * 3600:
            self._cancel_order(t + (window_end - t) * rng.uniform(0.1, 0.6))

    def _add_ancillary(self, t: datetime) -> None:
        o, rng = self.order, self.rng
        pax = rng.choice([p for p in o["passengers"] if p["ptc"] != "INF"])
        kind = rng.choice(["SEAT", "BAG", "LOUNGE", "WIFI", "MEAL"])
        segs = [s["segment_id"] for s in o["segments"]]
        seg_ids = [rng.choice(segs)] if kind in ("SEAT", "LOUNGE", "WIFI") else segs
        item = self.add_ancillary(kind, pax["pax_id"], seg_ids)
        total = item["price"]["total"]
        self.event(
            t,
            "ITEM_ADDED",
            f"{item['services'][0]['description']} added for {pax['pax_id']}",
            item_ids=[item["item_id"]],
            amount=total,
        )
        self.pay(t + timedelta(minutes=1), total)
        self.event(
            t + timedelta(minutes=1), "PAYMENT", f"Payment of {total:.2f} received", amount=total
        )
        self._issue_documents(t + timedelta(minutes=2), [item])

    def _cancel_ancillary(self, t: datetime) -> None:
        o = self.order
        candidates = [
            i for i in o["order_items"] if i["type"] not in ("FLIGHT", "FEE") and is_active(i)
        ]
        if not candidates:
            return self._add_ancillary(t)
        item = self.rng.choice(candidates)
        item["status"] = "CANCELLED"
        for svc in item["services"]:
            svc["status"] = "CANCELLED"
        for doc in o["documents"]:
            if item["item_id"] in doc["item_ids"] and is_active(doc):
                doc["status"] = "REFUNDED"
        amount = item["price"]["total"]
        self.event(
            t,
            "ITEM_CANCELLED",
            f"{item['services'][0]['description']} cancelled",
            item_ids=[item["item_id"]],
        )
        self.pay(t + timedelta(minutes=2), amount, ptype="REFUND")
        self.event(
            t + timedelta(minutes=2),
            "REFUND",
            f"Refund of {amount:.2f} issued",
            actor="SYSTEM",
            item_ids=[item["item_id"]],
            amount=amount,
        )

    def _schedule_change(self, t: datetime) -> None:
        segs = self.order["segments"]
        idx = self.rng.randrange(len(segs))
        seg = segs[idx]
        delta = timedelta(minutes=self.rng.choice([-60, -30, 25, 45, 90, 120, 180]))
        dep = datetime.fromisoformat(seg["departure"]) + delta
        arr = datetime.fromisoformat(seg["arrival"]) + delta
        if not self.segment_fits(idx, dep, arr) or dep <= t + timedelta(days=1):
            return
        old = seg["departure"]
        seg["departure"], seg["arrival"] = _ts(dep), _ts(arr)
        self.event(
            t,
            "SCHEDULE_CHANGE",
            f"Flight {seg['carrier']}{seg['flight_number']} {seg['origin']}-"
            f"{seg['destination']} retimed from {old} to {seg['departure']}",
            actor="AIRLINE",
        )

    def _pax_update(self, t: datetime) -> None:
        pax = self.order["passengers"][0]
        pax["phone"] = f"+1555{self.rng.randint(1000000, 9999999)}"
        self.event(t, "PAX_UPDATED", f"Contact details updated for {pax['pax_id']}")

    def _flight_change(self, t: datetime) -> None:
        """Voluntary change of the last segment's date: change fee, ticket exchange."""
        o, rng = self.order, self.rng
        idx = len(o["segments"]) - 1
        seg = o["segments"][idx]
        delta = timedelta(days=rng.randint(1, 3))
        dep = datetime.fromisoformat(seg["departure"]) + delta
        arr = datetime.fromisoformat(seg["arrival"]) + delta
        seg["departure"], seg["arrival"] = _ts(dep), _ts(arr)
        fee = {
            "item_id": self.next_id("ITEM"),
            "type": "FEE",
            "status": "ACTIVE",
            "description": "Change fee",
            "price": self.price(rng.choice([50, 75, 100, 150]), [], (0, 0)),
            "services": [],
        }
        o["order_items"].append(fee)
        flight_items = [i for i in o["order_items"] if i["type"] == "FLIGHT" and is_active(i)]
        self.event(
            t,
            "ORDER_CHANGED",
            f"Flight {seg['carrier']}{seg['flight_number']} moved to {seg['departure']}; "
            f"change fee {fee['price']['total']:.2f}",
            item_ids=[fee["item_id"]] + [i["item_id"] for i in flight_items],
            amount=fee["price"]["total"],
        )
        self.pay(t + timedelta(minutes=1), fee["price"]["total"])
        self.event(
            t + timedelta(minutes=1),
            "PAYMENT",
            f"Payment of {fee['price']['total']:.2f} received",
            amount=fee["price"]["total"],
        )
        exchanged = [d for d in o["documents"] if d["type"] == "TICKET" and is_active(d)]
        for doc in exchanged:
            doc["status"] = "EXCHANGED"
            new = self.issue(t + timedelta(minutes=3), "TICKET", doc["pax_id"], doc["item_ids"])
            self.event(
                t + timedelta(minutes=3),
                "DOCUMENT_ISSUED",
                f"TICKET {new['doc_id']} issued in exchange for {doc['doc_id']}",
                actor="SYSTEM",
                item_ids=doc["item_ids"],
            )

    def _cancel_order(self, t: datetime) -> None:
        o = self.order
        net_paid = sum(
            p["amount"] * (-1 if p["type"] == "REFUND" else 1)
            for p in o["payments"]
            if p["status"] == "SUCCESS"
        )
        for item in o["order_items"]:
            if is_active(item):
                item["status"] = "CANCELLED"
                for svc in item["services"]:
                    svc["status"] = "CANCELLED"
        for doc in o["documents"]:
            if is_active(doc):
                doc["status"] = "REFUNDED"
        for seg in o["segments"]:
            seg["status"] = "CANCELLED"
        fee = {
            "item_id": self.next_id("ITEM"),
            "type": "FEE",
            "status": "ACTIVE",
            "description": "Cancellation fee",
            "price": self.price(min(self.rng.choice([0, 50, 100, 200]), net_paid), [], (0, 0)),
            "services": [],
        }
        o["order_items"].append(fee)
        o["status"] = "CANCELLED"
        refund = r2(net_paid - fee["price"]["total"])
        self.event(
            t,
            "ORDER_CANCELLED",
            f"Order cancelled by customer; cancellation fee {fee['price']['total']:.2f}",
            item_ids=[fee["item_id"]],
        )
        if refund > 0:
            self.pay(t + timedelta(minutes=5), refund, ptype="REFUND")
            self.event(
                t + timedelta(minutes=5),
                "REFUND",
                f"Refund of {refund:.2f} issued",
                actor="SYSTEM",
                amount=refund,
            )


def generate_orders(n: int, seed: int = 0) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return [OrderSynth(rng, i).build() for i in range(n)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/synthetic/orders.jsonl")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for order in generate_orders(args.n, args.seed):
            f.write(json.dumps(order, ensure_ascii=False) + "\n")
    print(f"Wrote {args.n} synthetic orders to {out}")


if __name__ == "__main__":
    main()
