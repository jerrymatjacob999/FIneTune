"""EXAMPLE adapter: map an order-history JSON export to the canonical order model.

Copy this file (e.g. to adapters/my_oms.py), change the field names to match your data,
and pass it to the builder:

    airline-build-data --input data/raw/orders.json --adapter adapters/my_oms.py:adapt

Run `airline-profile data/raw/orders.json` first to see every field path in your files.

The source shape assumed here (a common pattern for OMS exports) is:

    {
      "orderId": "...", "ownerCode": "XA", "orderStatus": "OPENED", "currencyCode": "EUR",
      "creationDateTime": "...", "salesChannel": "WEB", "totalPrice": {"amount": 512.4},
      "travelers":  [{"travelerId", "ptc", "firstName", "lastName", "dateOfBirth",
                      "contact": {"email", "phone"}}],
      "segments":   [{"segmentKey", "marketingCarrier", "flightNumber", "dep": {"airport",
                      "dateTime"}, "arr": {...}, "cabinCode", "segmentStatus"}],
      "orderItems": [{"orderItemId", "productType", "statusCode", "price": {"baseAmount",
                      "taxes": [{"taxCode", "amount"}], "totalAmount"},
                      "services": [{"serviceId", "travelerRef", "segmentRefs", "status",
                                    "name"}]}],
      "payments":   [{"paymentId", "kind", "method", "amount", "status", "dateTime"}],
      "tickets":    [{"number", "docType", "travelerRef", "orderItemRefs", "status",
                      "issueDateTime"}],
      "orderHistory": [{"eventId", "eventDateTime", "eventType", "actorType", "channel",
                        "remarks", "orderItemRefs", "amount"}]
    }

If your export is one row per history event instead, use `--group-by <orderId field>`; the
adapter then receives {"order_id": ..., "events": [rows...]} and should rebuild the order
(usually from the latest snapshot in the rows) and the history list from the rows.
"""

from __future__ import annotations

from typing import Any

# Map your status/type vocabularies to the canonical ones (anything unmapped passes through).
ORDER_STATUS = {"OPENED": "ACTIVE", "CLOSED": "ACTIVE", "CANCELLED": "CANCELLED"}
ITEM_TYPE = {"AIR": "FLIGHT", "SEAT": "SEAT", "BAGGAGE": "BAG", "MEAL": "MEAL", "FEE": "FEE"}
EVENT_TYPE = {
    "CREATE": "ORDER_CREATED",
    "ADD_SERVICE": "ITEM_ADDED",
    "CANCEL_SERVICE": "ITEM_CANCELLED",
    "PAY": "PAYMENT",
    "REFUND": "REFUND",
    "ISSUE": "DOCUMENT_ISSUED",
    "SCHEDULE_CHANGE": "SCHEDULE_CHANGE",
    "CHANGE": "ORDER_CHANGED",
    "CANCEL": "ORDER_CANCELLED",
    "UPDATE_PAX": "PAX_UPDATED",
}


def _g(d: dict[str, Any] | None, *path: str, default: Any = None) -> Any:
    """Safe nested get: _g(rec, "dep", "airport")."""
    for key in path:
        if not isinstance(d, dict):
            return default
        d = d.get(key)
    return default if d is None else d


def adapt(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "order_id": raw["orderId"],
        "owner": raw.get("ownerCode"),
        "status": ORDER_STATUS.get(raw.get("orderStatus"), raw.get("orderStatus")),
        "created_at": raw.get("creationDateTime"),
        "channel": raw.get("salesChannel"),
        "currency": raw.get("currencyCode"),
        "total_amount": _g(raw, "totalPrice", "amount"),
        "passengers": [
            {
                "pax_id": t["travelerId"],
                "ptc": t.get("ptc"),
                "given_name": t.get("firstName"),
                "surname": t.get("lastName"),
                "birth_date": t.get("dateOfBirth"),
                "email": _g(t, "contact", "email"),
                "phone": _g(t, "contact", "phone"),
            }
            for t in raw.get("travelers", [])
        ],
        "segments": [
            {
                "segment_id": s["segmentKey"],
                "carrier": s.get("marketingCarrier"),
                "flight_number": s.get("flightNumber"),
                "origin": _g(s, "dep", "airport"),
                "destination": _g(s, "arr", "airport"),
                "departure": _g(s, "dep", "dateTime"),
                "arrival": _g(s, "arr", "dateTime"),
                "cabin": s.get("cabinCode"),
                "status": s.get("segmentStatus"),
            }
            for s in raw.get("segments", [])
        ],
        "order_items": [
            {
                "item_id": it["orderItemId"],
                "type": ITEM_TYPE.get(it.get("productType"), it.get("productType")),
                "status": it.get("statusCode"),
                "price": {
                    "base": _g(it, "price", "baseAmount"),
                    "taxes": [
                        {"code": x.get("taxCode"), "amount": x.get("amount")}
                        for x in _g(it, "price", "taxes", default=[])
                    ],
                    "total": _g(it, "price", "totalAmount"),
                },
                "services": [
                    {
                        "service_id": sv["serviceId"],
                        "pax_id": sv.get("travelerRef"),
                        "segment_ids": sv.get("segmentRefs", []),
                        "status": sv.get("status"),
                        "description": sv.get("name"),
                    }
                    for sv in it.get("services", [])
                ],
            }
            for it in raw.get("orderItems", [])
        ],
        "payments": [
            {
                "payment_id": p.get("paymentId"),
                "type": "REFUND" if p.get("kind") == "REFUND" else "PAYMENT",
                "method": p.get("method"),
                "amount": p.get("amount"),
                "status": p.get("status"),
                "timestamp": p.get("dateTime"),
            }
            for p in raw.get("payments", [])
        ],
        "documents": [
            {
                "doc_id": d.get("number"),
                "type": d.get("docType"),
                "pax_id": d.get("travelerRef"),
                "item_ids": d.get("orderItemRefs", []),
                "status": d.get("status"),
                "issued_at": d.get("issueDateTime"),
            }
            for d in raw.get("tickets", [])
        ],
        "history": [
            {
                "event_id": e.get("eventId"),
                "timestamp": e.get("eventDateTime"),
                "type": EVENT_TYPE.get(e.get("eventType"), e.get("eventType")),
                "actor": e.get("actorType"),
                "channel": e.get("channel"),
                "description": e.get("remarks"),
                "item_ids": e.get("orderItemRefs", []),
                "amount": e.get("amount"),
            }
            for e in raw.get("orderHistory", [])
        ],
    }
