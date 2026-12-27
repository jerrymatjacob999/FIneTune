"""Turn canonical orders into supervised training examples.

Each task generator reads a canonical order and returns question/answer pairs whose
answers are computed deterministically from the order, so labels are always correct
and the same code can score model output later. Tasks are grouped into categories:

    qa_*    order understanding (passengers, itinerary, items, prices, taxes, payments)
    hist_*  order history (timeline, events, item lifecycle)
    svc_*   servicing impact (cancel segment, remove item/passenger)
    ext_*   extraction and summaries (structured summary, customer itinerary)
    val_*   validation (detect consistency issues, incl. deliberately corrupted orders)

Add a use case by writing a new ``@task("name", "category")`` function.
"""

from __future__ import annotations

import copy
import json
import random
from collections import Counter
from collections.abc import Callable
from typing import Any

from .schema import (
    NON_ANCILLARY_TYPES,
    active_items,
    computed_total,
    is_active,
    iter_services,
    natural_key,
    pax_by_id,
    pax_name,
    payment_summary,
    r2,
    segment_by_id,
    sorted_segments,
    tax_breakdown,
    validate_order,
)

SYSTEM_PROMPT = (
    "You are an expert assistant for modern airline retailing (offers and orders, IATA ONE "
    "Order and NDC concepts). You are given one airline order as JSON: passengers, flight "
    "segments, order items with their services, prices and taxes, payments, issued documents "
    "(tickets and EMDs) and the order's event history. Answer precisely using only the order "
    "data. When asked for JSON, reply with valid JSON only."
)

TaskFn = Callable[[dict[str, Any], random.Random], list[dict[str, Any]]]
TASKS: dict[str, tuple[str, TaskFn]] = {}


def task(name: str, category: str):
    def register(fn: TaskFn) -> TaskFn:
        TASKS[name] = (category, fn)
        return fn

    return register


def qa(question: str, answer: Any, answer_type: str = "json", **extra) -> dict[str, Any]:
    return {"question": question, "answer": answer, "answer_type": answer_type, **extra}


def _sorted_ids(ids) -> list[str]:
    return sorted(set(ids), key=natural_key)


def _flight(seg: dict[str, Any]) -> str:
    return f"{seg.get('carrier') or ''}{seg.get('flight_number') or ''}"


def _money(amount: float, currency: str | None) -> str:
    return f"{r2(amount):.2f} {currency or ''}".strip()


# ---------------------------------------------------------------- order understanding


@task("qa_passengers", "qa")
def t_passengers(o, rng):
    if not o["passengers"]:
        return []
    q = rng.choice(
        [
            "List the passengers on this order with their passenger type code.",
            "Who is travelling on this order? Give each passenger's ID, name and PTC.",
        ]
    )
    ans = [
        {"pax_id": p["pax_id"], "name": pax_name(p), "ptc": p.get("ptc")} for p in o["passengers"]
    ]
    return [qa(q + " Return a JSON list.", ans)]


@task("qa_itinerary", "qa")
def t_itinerary(o, rng):
    if not o["segments"]:
        return []
    q = rng.choice(
        [
            "Describe the flight itinerary in order of departure.",
            "List all flight segments chronologically.",
        ]
    )
    ans = [
        {
            "segment_id": s["segment_id"],
            "flight": _flight(s),
            "origin": s.get("origin"),
            "destination": s.get("destination"),
            "departure": s.get("departure"),
            "arrival": s.get("arrival"),
            "status": s.get("status"),
        }
        for s in sorted_segments(o)
    ]
    return [qa(q + " Return a JSON list.", ans)]


@task("qa_total", "qa")
def t_total(o, rng):
    q = rng.choice(
        [
            "What is the total amount of this order?",
            "How much does this order cost in total?",
            "What is the current order total?",
        ]
    )
    return [qa(q, _money(o["total_amount"], o.get("currency")), "money")]


@task("qa_tax_breakdown", "qa")
def t_taxes(o, rng):
    taxes = tax_breakdown(o)
    if not taxes:
        return []
    q = rng.choice(
        [
            "Give the tax breakdown by tax code across all active order items.",
            "Sum the taxes per tax code for the active order items.",
        ]
    )
    return [qa(q + " Return a JSON object mapping tax code to amount.", taxes)]


@task("qa_pax_services", "qa")
def t_pax_services(o, rng):
    if not o["passengers"]:
        return []
    pax = rng.choice(o["passengers"])
    segs = segment_by_id(o)
    ans = []
    for item, svc in iter_services(o):
        if svc.get("pax_id") != pax["pax_id"]:
            continue
        ans.append(
            {
                "service_id": svc["service_id"],
                "item_id": item["item_id"],
                "type": item.get("type"),
                "description": svc.get("description"),
                "flights": [_flight(segs[s]) for s in svc["segment_ids"] if s in segs],
            }
        )
    q = rng.choice(
        [
            f"Which active services does passenger {pax_name(pax)} ({pax['pax_id']}) have?",
            f"List everything booked for {pax['pax_id']} that is still active, "
            "with the flights it applies to.",
        ]
    )
    return [qa(q + " Return a JSON list.", ans)]


@task("qa_item_details", "qa")
def t_item(o, rng):
    if not o["order_items"]:
        return []
    item = rng.choice(o["order_items"])
    paxes = pax_by_id(o)
    ans = {
        "item_id": item["item_id"],
        "type": item.get("type"),
        "status": item.get("status"),
        "price_total": item["price"].get("total"),
        "passengers": _sorted_ids(
            s["pax_id"] for s in item["services"] if s.get("pax_id") in paxes
        ),
        "service_count": len(item["services"]),
    }
    q = rng.choice(
        [
            f"What is order item {item['item_id']}, what is its status and price?",
            f"Describe order item {item['item_id']}.",
        ]
    )
    return [qa(q + " Return a JSON object.", ans)]


@task("qa_documents", "qa")
def t_documents(o, rng):
    if not o["documents"]:
        return []
    paxes = pax_by_id(o)
    ans = [
        {
            "doc_id": d.get("doc_id"),
            "type": d.get("type"),
            "status": d.get("status"),
            "passenger": pax_name(paxes[d["pax_id"]])
            if d.get("pax_id") in paxes
            else d.get("pax_id"),
            "item_ids": d["item_ids"],
        }
        for d in o["documents"]
    ]
    q = rng.choice(
        [
            "Which tickets and EMDs exist on this order, and what is their status?",
            "List all travel documents (tickets and EMDs) with passenger and status.",
        ]
    )
    return [qa(q + " Return a JSON list.", ans)]


@task("qa_payment_status", "qa")
def t_payments(o, rng):
    q = rng.choice(
        [
            "How much has been paid and refunded, and what balance is due?",
            "Summarize the payment position of this order.",
            "Is this order fully paid? Give paid, refunded, net paid and balance due.",
        ]
    )
    return [qa(q + " Return a JSON object.", payment_summary(o))]


@task("qa_ancillaries", "qa")
def t_ancillaries(o, rng):
    counts = Counter()
    for item, _svc in iter_services(o):
        if str(item.get("type")).upper() not in NON_ANCILLARY_TYPES:
            counts[item.get("type")] += 1
    q = rng.choice(
        [
            "How many active ancillary services are on this order, by type?",
            "Count the active non-flight services by service type.",
        ]
    )
    return [qa(q + " Return a JSON object (empty if none).", dict(sorted(counts.items())))]


# ---------------------------------------------------------------- history


def _event_view(e: dict[str, Any]) -> dict[str, Any]:
    return {"event_id": e.get("event_id"), "timestamp": e.get("timestamp"), "type": e.get("type")}


@task("hist_timeline", "hist")
def t_timeline(o, rng):
    if not o["history"]:
        return []
    events = sorted(o["history"], key=lambda e: str(e.get("timestamp") or ""))
    q = rng.choice(
        [
            "List the order history events in chronological order.",
            "Give the timeline of this order.",
        ]
    )
    return [
        qa(
            q + " Return a JSON list of {event_id, timestamp, type}.",
            [_event_view(e) for e in events],
        )
    ]


@task("hist_event_counts", "hist")
def t_event_counts(o, rng):
    if not o["history"]:
        return []
    counts = dict(sorted(Counter(e.get("type") for e in o["history"]).items()))
    q = rng.choice(
        [
            "How many history events of each type does this order have?",
            "Count the order history events by event type.",
        ]
    )
    return [qa(q + " Return a JSON object.", counts)]


@task("hist_creation", "hist")
def t_creation(o, rng):
    created = [e for e in o["history"] if str(e.get("type")).upper() == "ORDER_CREATED"]
    if not created:
        return []
    e = created[0]
    ans = {
        "timestamp": e.get("timestamp"),
        "channel": e.get("channel") or o.get("channel"),
        "actor": e.get("actor"),
    }
    q = rng.choice(
        [
            "When, through which channel and by whom was this order created?",
            "Describe how the order was originally created.",
        ]
    )
    return [qa(q + " Return a JSON object.", ans)]


@task("hist_last_change", "hist")
def t_last_change(o, rng):
    if not o["history"]:
        return []
    e = max(o["history"], key=lambda ev: str(ev.get("timestamp") or ""))
    ans = {**_event_view(e), "description": e.get("description"), "item_ids": e["item_ids"]}
    q = rng.choice(
        ["What was the most recent event on this order?", "What happened last to this order?"]
    )
    return [qa(q + " Return a JSON object.", ans)]


@task("hist_item_lifecycle", "hist")
def t_item_lifecycle(o, rng):
    touched = Counter(i for e in o["history"] for i in e["item_ids"])
    candidates = [i for i, n in touched.items() if n >= 2]
    if not candidates:
        return []
    item_id = rng.choice(sorted(candidates, key=natural_key))
    events = sorted(
        (e for e in o["history"] if item_id in e["item_ids"]),
        key=lambda e: str(e.get("timestamp") or ""),
    )
    q = (
        f"Trace the history of order item {item_id}. "
        "Return a JSON list of {event_id, timestamp, type}."
    )
    return [qa(q, [_event_view(e) for e in events])]


# ---------------------------------------------------------------- servicing impact


@task("svc_cancel_segment", "svc")
def t_cancel_segment(o, rng):
    segs = [s for s in o["segments"] if is_active(s)]
    if not segs:
        return []
    seg = rng.choice(segs)
    items, services = set(), set()
    for item, svc in iter_services(o):
        if seg["segment_id"] in svc["segment_ids"]:
            items.add(item["item_id"])
            services.add(svc["service_id"])
    docs = [
        d.get("doc_id")
        for d in o["documents"]
        if is_active(d) and items.intersection(d["item_ids"])
    ]
    ans = {
        "segment_id": seg["segment_id"],
        "affected_item_ids": _sorted_ids(items),
        "affected_service_ids": _sorted_ids(services),
        "affected_document_ids": sorted(docs),
    }
    q = rng.choice(
        [
            f"If flight {_flight(seg)} ({seg['segment_id']}, "
            f"{seg.get('origin')}-{seg.get('destination')}) were cancelled, "
            "which order items, services and documents would be affected?",
            f"Segment {seg['segment_id']} is being cancelled. What is impacted on this order?",
        ]
    )
    return [qa(q + " Return a JSON object.", ans)]


@task("svc_remove_item", "svc")
def t_remove_item(o, rng):
    items = active_items(o)
    if not items:
        return []
    item = rng.choice(items)
    remaining = r2(computed_total(o) - r2(item["price"].get("total")))
    ans = {
        "item_id": item["item_id"],
        "item_total": r2(item["price"].get("total")),
        "order_total_without_item": remaining,
        "currency": o.get("currency"),
    }
    q = (
        f"What is the value of order item {item['item_id']}, and what would the order total be "
        "without it (ignoring fees and fare rules)? Return a JSON object."
    )
    return [qa(q, ans)]


@task("svc_pax_links", "svc")
def t_pax_links(o, rng):
    if len(o["passengers"]) < 2:
        return []
    pax = rng.choice(o["passengers"])
    services, items = [], set()
    for item, svc in iter_services(o):
        if svc.get("pax_id") == pax["pax_id"]:
            services.append(svc["service_id"])
            items.add(item["item_id"])
    docs = [
        d.get("doc_id") for d in o["documents"] if d.get("pax_id") == pax["pax_id"] and is_active(d)
    ]
    ans = {
        "pax_id": pax["pax_id"],
        "item_ids": _sorted_ids(items),
        "service_ids": _sorted_ids(services),
        "document_ids": sorted(docs),
    }
    q = (
        f"If passenger {pax_name(pax)} ({pax['pax_id']}) were removed from the order, which active "
        "order items, services and documents are linked to them? Return a JSON object."
    )
    return [qa(q, ans)]


# ---------------------------------------------------------------- extraction


@task("ext_summary", "ext")
def t_summary(o, rng):
    segs = [s for s in sorted_segments(o) if is_active(s)]
    anc = Counter(
        i.get("type")
        for i in active_items(o)
        if str(i.get("type")).upper() not in NON_ANCILLARY_TYPES
    )
    ans = {
        "order_id": o["order_id"],
        "owner": o.get("owner"),
        "status": o.get("status"),
        "passenger_count": len(o["passengers"]),
        "passenger_types": dict(sorted(Counter(p.get("ptc") for p in o["passengers"]).items())),
        "route": [f"{s.get('origin')}-{s.get('destination')}" for s in segs],
        "first_departure": segs[0].get("departure") if segs else None,
        "ancillary_items": dict(sorted(anc.items())),
        "total_amount": r2(o["total_amount"]),
        "currency": o.get("currency"),
        "balance_due": payment_summary(o)["balance_due"],
        "history_events": len(o["history"]),
    }
    q = rng.choice(
        [
            "Produce a structured summary of this order.",
            "Summarize this order for an agent's dashboard.",
        ]
    )
    return [qa(q + " Return a JSON object.", ans)]


@task("ext_customer_itinerary", "ext")
def t_customer_itinerary(o, rng):
    segs = [s for s in sorted_segments(o) if is_active(s)]
    if not segs:
        return []
    paxes = pax_by_id(o)
    seg_map = segment_by_id(o)
    lines = [
        f"Booking reference: {o['order_id']}",
        "Passengers: " + ", ".join(pax_name(p) for p in o["passengers"]),
        "",
        "Flights:",
    ]
    for n, s in enumerate(segs, 1):
        lines.append(
            f"{n}. {_flight(s)} {s.get('origin')} to {s.get('destination')}, departs "
            f"{str(s.get('departure')).replace('T', ' ')[:16]}, arrives "
            f"{str(s.get('arrival')).replace('T', ' ')[:16]}"
            + (f", {s['cabin'].replace('_', ' ').title()}" if s.get("cabin") else "")
        )
    extras = []
    for item, svc in iter_services(o):
        if str(item.get("type")).upper() in NON_ANCILLARY_TYPES:
            continue
        who = pax_name(paxes[svc["pax_id"]]) if svc.get("pax_id") in paxes else svc.get("pax_id")
        flights = ", ".join(_flight(seg_map[x]) for x in svc["segment_ids"] if x in seg_map)
        extras.append(
            f"- {svc.get('description') or item.get('type')} for {who}"
            + (f" ({flights})" if flights else "")
        )
    if extras:
        lines += ["", "Extras:"] + extras
    pay = payment_summary(o)
    lines += [
        "",
        f"Total: {_money(o['total_amount'], o.get('currency'))}"
        + (
            f", balance due {_money(pay['balance_due'], o.get('currency'))}"
            if pay["balance_due"] > 0.01
            else ", fully paid"
        ),
    ]
    facts = [o["order_id"]] + [_flight(s) for s in segs] + [f"{r2(o['total_amount']):.2f}"]
    q = rng.choice(
        [
            "Write a short customer-facing itinerary for this order.",
            "Write the itinerary text to send to the customer.",
        ]
    )
    return [qa(q, "\n".join(lines), "text", facts=facts)]


# ---------------------------------------------------------------- validation


def corrupt(order: dict[str, Any], rng: random.Random) -> dict[str, Any] | None:
    """Return a copy of ``order`` with one injected inconsistency, or None if none applies."""
    clean = validate_order(order)
    kinds = [
        "total",
        "item_price",
        "drop_payment",
        "dangling_pax",
        "dangling_segment",
        "dangling_item",
        "missing_ticket",
        "cancelled_segment",
        "history_order",
    ]
    rng.shuffle(kinds)
    for kind in kinds:
        o = copy.deepcopy(order)
        items = active_items(o)
        services = [svc for _i, svc in iter_services(o)]
        if kind == "total":
            o["total_amount"] = r2(o["total_amount"] + rng.choice([10, 25, 50, 120]))
        elif kind == "item_price" and items:
            item = rng.choice(items)
            item["price"]["total"] = r2(item["price"]["total"] + rng.choice([5, 15, 40]))
        elif kind == "drop_payment":
            pays = [p for p in o["payments"] if str(p.get("type") or "PAYMENT").upper() != "REFUND"]
            if not pays:
                continue
            o["payments"].remove(rng.choice(pays))
        elif kind == "dangling_pax" and services:
            rng.choice(services)["pax_id"] = f"PAX{len(o['passengers']) + rng.randint(1, 9)}"
        elif kind == "dangling_segment" and services:
            rng.choice(services)["segment_ids"] = [f"SEG{len(o['segments']) + rng.randint(1, 9)}"]
        elif kind == "dangling_item" and o["documents"]:
            rng.choice(o["documents"])["item_ids"] = [
                f"ITEM{len(o['order_items']) + rng.randint(1, 9)}"
            ]
        elif kind == "missing_ticket":
            tickets = [
                d for d in o["documents"] if str(d.get("type")).upper() == "TICKET" and is_active(d)
            ]
            if not tickets:
                continue
            o["documents"].remove(rng.choice(tickets))
        elif kind == "cancelled_segment" and o["segments"] and services:
            seg_ids = sorted({s for svc in services for s in svc["segment_ids"]})
            if not seg_ids:
                continue
            target = rng.choice(seg_ids)
            for s in o["segments"]:
                if s["segment_id"] == target:
                    s["status"] = "CANCELLED"
        elif kind == "history_order" and len(o["history"]) >= 3:
            i = rng.randrange(1, len(o["history"]))
            a, b = o["history"][i - 1], o["history"][i]
            if a.get("timestamp") == b.get("timestamp"):
                continue
            o["history"][i - 1], o["history"][i] = b, a
        else:
            continue
        if validate_order(o) != clean:
            return o
    return None


VALIDATION_Q = (
    "Check this order for consistency issues. Use these codes: "
    + ", ".join(
        [
            "TOTAL_MISMATCH",
            "ITEM_PRICE_MISMATCH",
            "UNPAID_BALANCE",
            "OVERPAID",
            "DANGLING_PAX_REF",
            "DANGLING_SEGMENT_REF",
            "DANGLING_ITEM_REF",
            "MISSING_TICKET",
            "ACTIVE_SERVICE_ON_CANCELLED_SEGMENT",
            "HISTORY_OUT_OF_ORDER",
        ]
    )
    + ". Return a JSON list of the codes that apply (empty list if none)."
)


@task("val_issues", "val")
def t_validation(o, rng, allow_corruption: bool = True):
    out = [qa(VALIDATION_Q, validate_order(o))]
    if allow_corruption:
        bad = corrupt(o, rng)
        if bad is not None:
            out.append(qa(VALIDATION_Q, validate_order(bad), order=bad))
    return out


# ---------------------------------------------------------------- assembling records


def _prune(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _prune(v) for k, v in x.items() if v not in (None, "", [], {})}
    if isinstance(x, list):
        return [_prune(v) for v in x]
    return x


def serialize_order(order: dict[str, Any]) -> str:
    """Compact JSON for the prompt (empty fields dropped to save tokens)."""
    return json.dumps(_prune(order), ensure_ascii=False, separators=(",", ":"))


def format_answer(answer: Any, answer_type: str) -> str:
    if answer_type == "json":
        return json.dumps(answer, ensure_ascii=False)
    return str(answer)


def user_message(order_text: str, question: str) -> str:
    return f"Order:\n```json\n{order_text}\n```\n\n{question}"


def make_examples(
    order: dict[str, Any],
    rng: random.Random,
    tasks: list[str] | None = None,
    raw_view: str | None = None,
) -> list[dict[str, Any]]:
    """Build chat-format training records for one canonical order.

    ``raw_view``: if given, this text is shown as the order instead of the canonical JSON
    (answers are still computed from the canonical order). Corrupted-order validation
    examples need the canonical view, so they are skipped in raw view.
    """
    canonical_text = serialize_order(order)
    records = []
    for name in tasks or list(TASKS):
        category, fn = TASKS[name]
        if name == "val_issues":
            items = fn(order, rng, allow_corruption=raw_view is None)
        else:
            items = fn(order, rng)
        for item in items:
            if "order" in item:
                shown = serialize_order(item["order"])
            else:
                shown = raw_view if raw_view is not None else canonical_text
            records.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_message(shown, item["question"])},
                        {
                            "role": "assistant",
                            "content": format_answer(item["answer"], item["answer_type"]),
                        },
                    ],
                    "task": name,
                    "category": category,
                    "answer_type": item["answer_type"],
                    "order_id": order["order_id"],
                    "facts": item.get("facts", []),
                }
            )
    return records
