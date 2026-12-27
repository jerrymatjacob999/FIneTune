"""Canonical airline order model and consistency checks.

Every source format is mapped (by an adapter) to this one structure, loosely aligned with
IATA ONE Order concepts. See docs/airline_order_schema.md for the full field reference.

    order_id, owner, status, created_at, channel, currency, total_amount
    passengers[]   pax_id, ptc (ADT/CHD/INF), given_name, surname, birth_date, email, phone
    segments[]     segment_id, carrier, flight_number, origin, destination, departure,
                   arrival, cabin, status
    order_items[]  item_id, type (FLIGHT/SEAT/BAG/MEAL/.../FEE), status,
                   price {base, taxes[{code, amount}], total},
                   services[{service_id, pax_id, segment_ids[], status, description}]
    payments[]     payment_id, type (PAYMENT/REFUND), method, amount, status, timestamp
    documents[]    doc_id, type (TICKET/EMD), pax_id, item_ids[], status, issued_at
    history[]      event_id, timestamp, type, actor, channel, description, item_ids[], amount
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterator
from datetime import datetime
from typing import Any

LIST_FIELDS = ("passengers", "segments", "order_items", "payments", "documents", "history")
INACTIVE_STATUSES = {
    "CANCELLED",
    "CANCELED",
    "REFUNDED",
    "VOID",
    "VOIDED",
    "EXCHANGED",
    "REMOVED",
    "DELETED",
}
SETTLED_PAYMENT_STATUSES = {"SUCCESS", "SUCCEEDED", "SETTLED", "CAPTURED", "COMPLETED", "PAID"}
NON_ANCILLARY_TYPES = {"FLIGHT", "FEE"}

ISSUE_CODES = {
    "TOTAL_MISMATCH": "total_amount differs from the sum of active order item totals",
    "ITEM_PRICE_MISMATCH": "an item's price total differs from base + taxes",
    "UNPAID_BALANCE": "settled payments minus refunds are less than the order total",
    "OVERPAID": "settled payments minus refunds exceed the order total",
    "DANGLING_PAX_REF": "a service references a passenger that is not on the order",
    "DANGLING_SEGMENT_REF": "a service references a segment that is not on the order",
    "DANGLING_ITEM_REF": "a document references an order item that does not exist",
    "MISSING_TICKET": "an active flight service has no issued ticket for its passenger",
    "ACTIVE_SERVICE_ON_CANCELLED_SEGMENT": "an active service is on a cancelled segment",
    "HISTORY_OUT_OF_ORDER": "history events are not in chronological order",
}


def r2(value: Any) -> float:
    """Round money to 2 decimals (and turn -0.0 into 0.0)."""
    return round(float(value or 0), 2) + 0.0


def natural_key(value: str) -> list:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(value))]


def parse_ts(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def is_active(entity: dict[str, Any]) -> bool:
    return str(entity.get("status") or "ACTIVE").upper() not in INACTIVE_STATUSES


def normalize_order(order: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy with defaults filled in, so downstream code can rely on the shape."""
    o = copy.deepcopy(order)
    if not o.get("order_id"):
        raise ValueError("order has no order_id")
    o["order_id"] = str(o["order_id"])
    o.setdefault("status", "ACTIVE")
    for field in LIST_FIELDS:
        o[field] = list(o.get(field) or [])
    for item in o["order_items"]:
        item["services"] = list(item.get("services") or [])
        price = item.setdefault("price", {}) or {}
        item["price"] = price
        price["taxes"] = list(price.get("taxes") or [])
        if price.get("total") is None:
            price["total"] = r2(
                float(price.get("base") or 0)
                + sum(float(t.get("amount") or 0) for t in price["taxes"])
            )
        for svc in item["services"]:
            svc["segment_ids"] = list(svc.get("segment_ids") or [])
    for doc in o["documents"]:
        doc["item_ids"] = list(doc.get("item_ids") or [])
    for event in o["history"]:
        event["item_ids"] = list(event.get("item_ids") or [])
    if o.get("total_amount") is None:
        o["total_amount"] = computed_total(o)
    return o


# ---------------------------------------------------------------- lookups and derived values


def pax_by_id(order: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {p["pax_id"]: p for p in order["passengers"]}


def segment_by_id(order: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {s["segment_id"]: s for s in order["segments"]}


def pax_name(pax: dict[str, Any]) -> str:
    return " ".join(x for x in (pax.get("given_name"), pax.get("surname")) if x) or pax["pax_id"]


def active_items(order: dict[str, Any]) -> list[dict[str, Any]]:
    return [i for i in order["order_items"] if is_active(i)]


def iter_services(
    order: dict[str, Any], active_only: bool = True
) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    for item in order["order_items"]:
        if active_only and not is_active(item):
            continue
        for svc in item["services"]:
            if active_only and not is_active(svc):
                continue
            yield item, svc


def item_total(item: dict[str, Any]) -> float:
    return r2(item["price"].get("total"))


def computed_total(order: dict[str, Any]) -> float:
    return r2(sum(item_total(i) for i in active_items(order)))


def tax_breakdown(order: dict[str, Any]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for item in active_items(order):
        for tax in item["price"]["taxes"]:
            code = str(tax.get("code") or "UNKNOWN")
            totals[code] = totals.get(code, 0.0) + float(tax.get("amount") or 0)
    return {k: r2(v) for k, v in sorted(totals.items())}


def payment_summary(order: dict[str, Any]) -> dict[str, Any]:
    paid = refunded = 0.0
    for p in order["payments"]:
        if str(p.get("status") or "SUCCESS").upper() not in SETTLED_PAYMENT_STATUSES:
            continue
        amount = float(p.get("amount") or 0)
        if str(p.get("type") or "PAYMENT").upper() == "REFUND":
            refunded += amount
        else:
            paid += amount
    net = r2(paid - refunded)
    return {
        "paid": r2(paid),
        "refunded": r2(refunded),
        "net_paid": net,
        "balance_due": r2(r2(order["total_amount"]) - net),
        "currency": order.get("currency"),
    }


def sorted_segments(order: dict[str, Any]) -> list[dict[str, Any]]:
    return sorted(order["segments"], key=lambda s: (str(s.get("departure") or ""), s["segment_id"]))


# ---------------------------------------------------------------- validation


def validate_order(order: dict[str, Any]) -> list[str]:
    """Return the sorted list of ISSUE_CODES that apply to ``order``."""
    issues: set[str] = set()
    paxes, segs = pax_by_id(order), segment_by_id(order)
    item_ids = {i["item_id"] for i in order["order_items"]}

    if abs(r2(order["total_amount"]) - computed_total(order)) > 0.01:
        issues.add("TOTAL_MISMATCH")
    for item in active_items(order):
        price = item["price"]
        if price.get("base") is not None:
            expected = float(price["base"]) + sum(
                float(t.get("amount") or 0) for t in price["taxes"]
            )
            if abs(r2(expected) - item_total(item)) > 0.01:
                issues.add("ITEM_PRICE_MISMATCH")

    order_active = is_active(order)
    balance = payment_summary(order)["balance_due"]
    if balance > 0.01 and order_active:
        issues.add("UNPAID_BALANCE")
    if balance < -0.01:
        issues.add("OVERPAID")

    for item, svc in iter_services(order, active_only=False):
        if svc.get("pax_id") and svc["pax_id"] not in paxes:
            issues.add("DANGLING_PAX_REF")
        for seg_id in svc["segment_ids"]:
            if seg_id not in segs:
                issues.add("DANGLING_SEGMENT_REF")
            elif (
                is_active(item)
                and is_active(svc)
                and str(segs[seg_id].get("status") or "").upper() in INACTIVE_STATUSES
            ):
                issues.add("ACTIVE_SERVICE_ON_CANCELLED_SEGMENT")

    for doc in order["documents"]:
        if any(i not in item_ids for i in doc["item_ids"]):
            issues.add("DANGLING_ITEM_REF")

    if order_active:
        tickets = [
            d
            for d in order["documents"]
            if str(d.get("type") or "").upper() == "TICKET" and is_active(d)
        ]
        for item, svc in iter_services(order):
            if str(item.get("type") or "").upper() != "FLIGHT":
                continue
            covered = any(
                d.get("pax_id") == svc.get("pax_id") and item["item_id"] in d["item_ids"]
                for d in tickets
            )
            if not covered:
                issues.add("MISSING_TICKET")

    stamps = [parse_ts(e.get("timestamp")) for e in order["history"]]
    stamps = [s for s in stamps if s is not None]
    try:
        if any(b < a for a, b in zip(stamps, stamps[1:], strict=False)):
            issues.add("HISTORY_OUT_OF_ORDER")
    except TypeError:  # mix of naive and timezone-aware timestamps
        pass

    return sorted(issues)
