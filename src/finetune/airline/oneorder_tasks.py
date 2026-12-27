"""Training tasks for ONE Order change-log orders.

All structure answers are computed from the reconstructed snapshots, using the same typed
ids the model sees in the rendered order (IND1, PRD2, OI1, SI9, TKT1, ...). Diagnosis
answers come from the dataset labels (scenario, category, summary).

Categories:
    diag  what went wrong (failure scenario or no fault) and a written summary
    oo    order structure: passengers, itinerary, items/services, tickets, payments, rules
    ver   version history: per-version changes, state at a version, status history
    svc   servicing impact and reference lookups
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from typing import Any

from .oneorder import (
    SECTION_TYPE,
    compact_entity,
    diff_states,
    snapshots,
    typed_id,
)
from .schema import natural_key, r2

SYSTEM_PROMPT = (
    "You are an expert in modern airline retailing (offers and orders, IATA ONE Order and NDC "
    "concepts) and order servicing. You are given one airline order: a header, its CURRENT "
    "STATE as JSON and its CHANGE HISTORY by version. Entities have typed ids: IND individual, "
    "CON contact, PRD product (journey, segment, ancillary, SSR, fee, compensation), OI order "
    "item, SI service item, RUL order rule, FC fare component, BAL order balance, TKT ticket, "
    "PAY payment, NOTE order note; 'refs' lists the entities an entity relates to. Answer "
    "precisely from the order data. When asked for JSON, reply with valid JSON only."
)

INACTIVE_SERVICE = {"CANCELLED", "REPLACED", "SPLIT_OUT", "INVALIDATED"}
STATUS_FIELDS = {
    "ORDER_ITEM": "orderItemStatus",
    "SERVICE_ITEM": "serviceStatus",
    "TICKET": "ticketStatus",
    "PAYMENT": "paymentStatus",
}


class OrderView:
    """Pre-computed, typed view of one order shared by all task generators."""

    def __init__(
        self, raw: dict[str, Any], label: dict[str, Any] | None, strip_keys: set[str] = frozenset()
    ):
        self.raw = raw
        self.label = label or {}
        self.strip_keys = strip_keys
        self.snaps = snapshots(raw)
        self.version, self.state = self.snaps[-1]
        self.order_id = self.state.get("orderId") or raw.get("orderId")

        def comp(section):
            return [
                compact_entity(e, SECTION_TYPE[section], strip_keys)
                for e in self.state.get(section) or []
            ]

        self.individuals = comp("individuals")
        self.products = comp("products")
        self.items = comp("orderItems")
        self.rules = comp("orderRules")
        self.fares = comp("fareComponents")
        self.balances = comp("orderBalances")
        self.tickets = comp("tickets")
        self.payments = comp("paymentFunctions")
        self.product_by_id = {p["id"]: p for p in self.products}
        self.pax_by_id = {p["id"]: p for p in self.individuals}
        self.services = [(it, si) for it in self.items for si in it.get("serviceItems", [])]

    # ------------------------------------------------------------ helpers

    def pax_name(self, pax_id: str) -> str:
        p = self.pax_by_id.get(pax_id, {})
        return " ".join(x for x in (p.get("givenName"), p.get("surname")) if x) or pax_id

    def segments(self) -> list[dict[str, Any]]:
        segs = [p for p in self.products if p.get("productSubType") == "SEGMENT"]
        return sorted(segs, key=lambda p: (self.dep(p), natural_key(p["id"])))

    @staticmethod
    def dep(p: dict[str, Any]) -> str:
        return str(
            p.get("productAttributes", {})
            .get("categorySpecificAttributes", {})
            .get("dep", {})
            .get("scheduledDateTime")
            or ""
        )

    def flight(self, p: dict[str, Any]) -> str:
        info = (
            p.get("productAttributes", {})
            .get("productSpecificAttributes", {})
            .get("marketingCarrierInfo", {})
        )
        return f"{info.get('carrierCode', '')}{info.get('marketingCarrierNumberText', '')}"

    def route(self, p: dict[str, Any]) -> tuple[str | None, str | None]:
        csa = p.get("productAttributes", {}).get("categorySpecificAttributes", {})
        return csa.get("dep", {}).get("locationCode"), csa.get("arrival", {}).get("locationCode")

    @staticmethod
    def cancelled(p: dict[str, Any]) -> bool:
        return bool(p.get("attributeExtensions", {}).get("cancelledInd"))

    def refs(self, entity: dict[str, Any], prefix: str) -> list[str]:
        return [r for r in entity.get("refs", []) if r.startswith(prefix)]

    def service_view(self, item, si) -> dict[str, Any]:
        prods = self.refs(si, "PRD")
        prod = self.product_by_id.get(prods[0], {}) if prods else {}
        out = {
            "service_item": si["id"],
            "order_item": item["id"],
            "passenger": (self.refs(si, "IND") or [None])[0],
            "product": prods[0] if prods else None,
            "product_type": prod.get("productSubType"),
            "status": si.get("serviceStatus"),
        }
        if prod.get("productSubType") == "SEGMENT":
            out["flight"] = self.flight(prod)
        return out


def qa(question: str, answer: Any, answer_type: str = "json", **extra) -> dict[str, Any]:
    return {"question": question, "answer": answer, "answer_type": answer_type, **extra}


TaskFn = Callable[[OrderView, random.Random], list[dict[str, Any]]]
TASKS: dict[str, tuple[str, TaskFn]] = {}


def task(name: str, category: str):
    def register(fn):
        TASKS[name] = (category, fn)
        return fn

    return register


# ---------------------------------------------------------------- diagnosis (labels)

DIAG_Q = [
    "Review this order and its change history. Did a servicing failure occur? Classify it.",
    "Diagnose this order: was anything handled incorrectly, and if so which failure scenario "
    "does it match?",
    "Assess the servicing of this order. Is it a failure or a correctly handled (no fault) "
    "case, and which scenario?",
]


def diagnosis(label: dict[str, Any]) -> dict[str, Any]:
    failure = str(label.get("label", "")).upper() == "FAILURE"
    return {
        "outcome": "FAILURE" if failure else "NO_FAULT",
        "category": label.get("category"),
        "scenario_id": label.get("scenarioId"),
        "scenario": label.get("scenarioName"),
    }


@task("diag_outcome", "diag")
def t_diag(v: OrderView, rng):
    if not v.label.get("scenarioId"):
        return []
    q = rng.choice(DIAG_Q) + " Return JSON with outcome, category, scenario_id and scenario."
    return [qa(q, diagnosis(v.label))]


FLIGHT_RE = re.compile(r"\b[A-Z0-9]{2}\d{1,4}\b")


@task("diag_summary", "diag")
def t_summary(v: OrderView, rng):
    summary = v.label.get("orderSummary")
    if not summary:
        return []
    flights = {v.flight(p) for p in v.products if p.get("productSubType") == "SEGMENT"}
    facts = sorted({f for f in FLIGHT_RE.findall(summary) if f in flights})
    q = rng.choice(
        [
            "Write a short summary of this booking and what happened to it.",
            "Summarize this order for a customer-service supervisor: the booking, then what went "
            "right or wrong.",
        ]
    )
    return [qa(q, summary, "text", facts=facts)]


# ---------------------------------------------------------------- order structure


@task("oo_passengers", "oo")
def t_passengers(v: OrderView, rng):
    ans = []
    for p in v.individuals:
        entry = {
            "id": p["id"],
            "name": v.pax_name(p["id"]),
            "type": p.get("individualTypeCode"),
            "age": p.get("age"),
        }
        tiers = [a.get("tierLevel") for a in p.get("loyaltyProgramAccount", [])]
        if tiers:
            entry["loyalty_tier"] = tiers[0]
        ans.append(entry)
    q = rng.choice(
        [
            "Who are the passengers on this order?",
            "List the individuals on the order with type, age and loyalty tier.",
        ]
    )
    return [qa(q + " Return a JSON list.", ans)] if ans else []


@task("oo_itinerary", "oo")
def t_itinerary(v: OrderView, rng):
    segs = v.segments()
    if not segs:
        return []
    ans = []
    for p in segs:
        o, d = v.route(p)
        ans.append(
            {
                "id": p["id"],
                "flight": v.flight(p),
                "origin": o,
                "destination": d,
                "departure": v.dep(p),
                "cancelled": v.cancelled(p),
            }
        )
    q = rng.choice(
        [
            "List all flight segments on this order chronologically, including cancelled ones.",
            "What is the flight itinerary (every segment product, in departure order)?",
        ]
    )
    return [qa(q + " Return a JSON list.", ans)]


@task("oo_order_item", "oo")
def t_order_item(v: OrderView, rng):
    if not v.items:
        return []
    item = rng.choice(v.items)
    ans = {
        "id": item["id"],
        "status": item.get("orderItemStatus"),
        "service_items": [v.service_view(item, si) for si in item.get("serviceItems", [])],
    }
    q = (
        f"Describe order item {item['id']}: its status and each service item with passenger, "
        "product and status. Return a JSON object."
    )
    return [qa(q, ans)]


@task("oo_pax_services", "oo")
def t_pax_services(v: OrderView, rng):
    if not v.individuals:
        return []
    pax = rng.choice(v.individuals)["id"]
    ans = [v.service_view(it, si) for it, si in v.services if pax in si.get("refs", [])]
    q = (
        f"List every service item for {v.pax_name(pax)} ({pax}), whatever its status, with "
        "order item, product, product type and status. Return a JSON list."
    )
    return [qa(q, ans)]


@task("oo_tickets", "oo")
def t_tickets(v: OrderView, rng):
    if not v.tickets:
        return []
    ans = [
        {
            "id": t["id"],
            "ticket_number": t.get("ticketNumber"),
            "passenger": (v.refs(t, "IND") or [None])[0],
            "status": t.get("ticketStatus"),
            "coupons": [
                {"flight": c.get("flightNumber"), "status": c.get("couponStatus")}
                for c in t.get("coupons", [])
            ],
        }
        for t in v.tickets
    ]
    q = rng.choice(
        [
            "List the tickets with passenger, status and coupon statuses.",
            "What is the ticketing position of this order (each ticket and its coupons)?",
        ]
    )
    return [qa(q + " Return a JSON list.", ans)]


@task("oo_payments", "oo")
def t_payments(v: OrderView, rng):
    pays = [
        {
            "id": p["id"],
            "purpose": p.get("paymentPurpose"),
            "method": p.get("paymentMethodType"),
            "amount": p.get("paymentAmount", {}).get("amount"),
            "currency": p.get("paymentAmount", {}).get("currencyCode"),
            "status": p.get("paymentStatus"),
        }
        for p in v.payments
    ]
    ans = {
        "payments": pays,
        "total_owed": r2(sum(b.get("totalOwed") or 0 for b in v.balances)),
        "total_paid": r2(sum(b.get("totalPaid") or 0 for b in v.balances)),
        "outstanding": r2(sum(b.get("outstandingBalanceAmount") or 0 for b in v.balances)),
    }
    q = rng.choice(
        [
            "Summarize the payments and the order balance.",
            "What has been paid on this order, with what status, and what is "
            "outstanding across the order balances?",
        ]
    )
    return [qa(q + " Return a JSON object.", ans)]


@task("oo_fare_rules", "oo")
def t_fare_rules(v: OrderView, rng):
    if not v.fares:
        return []
    fc = rng.choice(v.fares)
    rules = [
        {
            "rule": r["id"],
            "restriction": r.get("typeOfRestriction"),
            "allowed": r.get("allowedModificationInd"),
            "fee": r.get("feeAmount", {}).get("amount"),
        }
        for r in v.rules
        if fc["id"] in r.get("refs", [])
    ]
    ans = {
        "fare_component": fc["id"],
        "fare_basis": fc.get("fareBasis"),
        "order_items": v.refs(fc, "OI"),
        "rules": rules,
    }
    q = (
        f"What are the fare basis, order items and change/refund rules of fare component "
        f"{fc['id']}? Return a JSON object."
    )
    return [qa(q, ans)]


# ---------------------------------------------------------------- version history


def _version_diffs(v: OrderView):
    out = []
    for (_pv, prev), (ver, cur) in zip(v.snaps, v.snaps[1:], strict=False):
        changes, added = diff_states(prev, cur, v.strip_keys)
        out.append((ver, (cur.get("lastModifiedInfo") or {}).get("dateTime"), changes, added))
    return out


@task("ver_log", "ver")
def t_version_log(v: OrderView, rng):
    diffs = _version_diffs(v)
    if not diffs:
        return []
    ans = [
        {
            "version": ver,
            "timestamp": ts,
            "added": sorted({a["entity"] for a in added}, key=natural_key),
            "changed": sorted({c["entity"] for c in changes}, key=natural_key),
        }
        for ver, ts, changes, added in diffs
    ]
    q = (
        "For each version after creation, give its timestamp, the entities added and the "
        "entities changed. Return a JSON list."
    )
    return [qa(q, ans)]


@task("ver_changes", "ver")
def t_version_changes(v: OrderView, rng):
    options = [d for d in _version_diffs(v) if 0 < len(d[2]) + len(d[3]) <= 30]
    if not options:
        return []
    ver, _ts, changes, added = rng.choice(options)
    ans = {
        "version": ver,
        "added": [a["entity"] for a in added],
        "changes": [
            {"entity": c["entity"], "field": c["field"], "old": c["old"], "new": c["new"]}
            for c in changes
        ],
    }
    q = (
        f"What exactly changed in version {ver}? List added entities and every field change "
        "with old and new values. Return a JSON object."
    )
    return [qa(q, ans)]


def _status_timeline(v: OrderView) -> dict[str, list[tuple[int, str]]]:
    """{typed id: [(version, status)]} for entities with a status field, per version."""
    timeline: dict[str, list[tuple[int, str]]] = {}
    for ver, state in v.snaps:
        for section, etype in SECTION_TYPE.items():
            if section == "serviceItems":
                continue
            for ent in state.get(section) or []:
                entities = [(etype, ent)] + [
                    ("SERVICE_ITEM", s) for s in ent.get("serviceItems") or []
                ]
                for t, e in entities:
                    field = STATUS_FIELDS.get(t)
                    if field and e.get(field):
                        timeline.setdefault(typed_id(t, e.get("entityId")), []).append(
                            (ver, e[field])
                        )
    return timeline


@task("ver_state_at", "ver")
def t_state_at(v: OrderView, rng):
    changed = {k: tl for k, tl in _status_timeline(v).items() if len({s for _, s in tl}) > 1}
    if not changed:
        return []
    eid = rng.choice(sorted(changed, key=natural_key))
    ver, status = rng.choice(changed[eid])
    q = f"What was the status of {eid} after version {ver}? Answer with the status code only."
    return [qa(q, status, "label")]


@task("ver_status_history", "ver")
def t_status_history(v: OrderView, rng):
    changed = {k: tl for k, tl in _status_timeline(v).items() if len({s for _, s in tl}) > 1}
    if not changed:
        return []
    eid = rng.choice(sorted(changed, key=natural_key))
    ans, last = [], None
    for ver, status in changed[eid]:
        if status != last:
            ans.append({"version": ver, "status": status})
            last = status
    q = (
        f"Trace the status of {eid} through the versions: list each version where it took a "
        "new status. Return a JSON list."
    )
    return [qa(q, ans)]


# ---------------------------------------------------------------- servicing and references


@task("svc_segment_impact", "svc")
def t_segment_impact(v: OrderView, rng):
    segs = [p for p in v.segments() if not v.cancelled(p)]
    if not segs:
        return []
    seg = rng.choice(segs)
    flight = v.flight(seg)
    services = [
        (it, si)
        for it, si in v.services
        if seg["id"] in si.get("refs", []) and si.get("serviceStatus") not in INACTIVE_SERVICE
    ]
    tickets = [
        t["id"]
        for t in v.tickets
        if any(c.get("flightNumber") == flight for c in t.get("coupons", []))
    ]
    ans = {
        "segment": seg["id"],
        "flight": flight,
        "service_items": sorted({si["id"] for _, si in services}, key=natural_key),
        "order_items": sorted({it["id"] for it, _ in services}, key=natural_key),
        "passengers": sorted({r for _, si in services for r in v.refs(si, "IND")}, key=natural_key),
        "tickets": sorted(tickets, key=natural_key),
    }
    o, d = v.route(seg)
    q = (
        f"If segment {seg['id']} ({flight} {o}-{d}) were cancelled now, which live service "
        "items, order items, passengers and tickets would be affected? Return a JSON object."
    )
    return [qa(q, ans)]


@task("svc_lookup", "svc")
def t_lookup(v: OrderView, rng):
    if not v.services:
        return []
    item, si = rng.choice(v.services)
    ans = v.service_view(item, si)
    ans["passenger_name"] = v.pax_name(ans["passenger"]) if ans["passenger"] else None
    q = (
        f"Which order item, passenger and product does service item {si['id']} belong to, and "
        "what is its status? Return a JSON object."
    )
    return [qa(q, ans)]
