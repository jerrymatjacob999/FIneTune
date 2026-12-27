"""ONE Order-style change-log orders: reconstruction, compact rendering and diffs.

Source shape (one JSON file per order)::

    {"orderId": ..., "orderSummary": "...",
     "changeGroup": [{"changeOperationGroup": [
         {"orderVersionNumber": 1, "changeOperation": [{"changeTypeCode": "CREATE",
                                                        "new": {"order": {...full order...}}}]},
         {"orderVersionNumber": 2, "changeOperation": [{"changeTypeCode": "MODIFY",
                                                        "new": {"order": {...changed...}},
                                                        "old": {"order": {...previous...}}}]},
         ...]}]}

The order is an entity graph (individuals, contacts, products, orderItems with serviceItems,
orderRules, orderBalances, fareComponents, tickets, paymentFunctions, orderNotes) whose
entities carry an ``entityId`` and point at each other through ``relationships``.
A MODIFY carries only changed entities, so the state at version N is the CREATE snapshot
with every delta up to N merged in by ``entityId``.

For the model, each order is rendered as: a header, the CURRENT STATE (latest snapshot,
compacted) and a CHANGE HISTORY listing, per version, the field-level changes, the entities
added and the order notes written. Entities get short typed ids (IND1, PRD2, OI1, SI9, TKT1,
...) and ``relationships`` become lists of those ids, so references are easy to follow.
"""

from __future__ import annotations

import copy
import json
from typing import Any

# Short prefixes for typed entity ids, keyed by entityType (as used in entityRefType too).
TYPE_PREFIX = {
    "INDIVIDUAL": "IND",
    "CONTACT": "CON",
    "PRODUCT": "PRD",
    "ORDER_ITEM": "OI",
    "SERVICE_ITEM": "SI",
    "ORDER_RULE": "RUL",
    "ORDER_BALANCE": "BAL",
    "FARE_COMPONENT_INFO": "FC",
    "TICKET": "TKT",
    "PAYMENT": "PAY",
    "ORDER_NOTE": "NOTE",
    "DISTRIBUTION_CHAIN_LINK": "DCL",
}
SECTION_TYPE = {
    "individuals": "INDIVIDUAL",
    "contacts": "CONTACT",
    "products": "PRODUCT",
    "orderItems": "ORDER_ITEM",
    "serviceItems": "SERVICE_ITEM",
    "orderRules": "ORDER_RULE",
    "orderBalances": "ORDER_BALANCE",
    "fareComponents": "FARE_COMPONENT_INFO",
    "tickets": "TICKET",
    "paymentFunctions": "PAYMENT",
    "orderNotes": "ORDER_NOTE",
}
SECTION_ORDER = [
    "individuals",
    "contacts",
    "products",
    "orderItems",
    "orderRules",
    "fareComponents",
    "orderBalances",
    "tickets",
    "paymentFunctions",
]
# Bookkeeping fields that add tokens but no meaning for the model.
DROP_KEYS = {"entityType", "version", "productCatalogVersion", "createdBy", "modifiedBy"}
HEADER_KEYS = {
    "orderId",
    "ownerCode",
    "pointOfSale",
    "orderVersionNumber",
    "createdInfo",
    "lastModifiedInfo",
    "orderLockInd",
    "attributeExtensions",
}


def typed_id(entity_type: str | None, entity_id: Any) -> str:
    prefix = TYPE_PREFIX.get(str(entity_type), str(entity_type or "E")[:3].upper())
    return f"{prefix}{entity_id}"


# ---------------------------------------------------------------- versions and merging


def versions(raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten changeGroup/changeOperationGroup into a list sorted by version number:
    [{"version": n, "type": "CREATE"|"MODIFY", "new": {...order...}, "old": {...}}]."""
    out = []
    for group in raw.get("changeGroup") or []:
        for cog in group.get("changeOperationGroup") or []:
            for op in cog.get("changeOperation") or []:
                out.append(
                    {
                        "version": cog.get("orderVersionNumber"),
                        "type": op.get("changeTypeCode"),
                        "new": (op.get("new") or {}).get("order") or {},
                        "old": (op.get("old") or {}).get("order") or {},
                    }
                )
    return sorted(out, key=lambda v: v["version"] or 0)


def _is_entity_list(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(x, dict) and "entityId" in x for x in value)
    )


def merge(base: Any, delta: Any) -> Any:
    """Merge a MODIFY delta into a snapshot: dicts recursively, entity lists by entityId
    (new entities appended), anything else replaced."""
    if isinstance(base, dict) and isinstance(delta, dict):
        out = dict(base)
        for key, value in delta.items():
            out[key] = merge(base[key], value) if key in base else copy.deepcopy(value)
        return out
    if _is_entity_list(base) and _is_entity_list(delta):
        out = [copy.deepcopy(x) for x in base]
        index = {x["entityId"]: i for i, x in enumerate(out)}
        for ent in delta:
            if ent["entityId"] in index:
                out[index[ent["entityId"]]] = merge(out[index[ent["entityId"]]], ent)
            else:
                index[ent["entityId"]] = len(out)
                out.append(copy.deepcopy(ent))
        return out
    return copy.deepcopy(delta)


def snapshots(raw: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    """[(version, full order state after that version)] in version order."""
    state: dict[str, Any] = {}
    out = []
    for v in versions(raw):
        state = (
            copy.deepcopy(v["new"])
            if v["type"] == "CREATE" or not state
            else merge(state, v["new"])
        )
        out.append((v["version"], state))
    return out


# ---------------------------------------------------------------- compaction


def _prune(value: Any) -> Any:
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k in DROP_KEYS:
                continue
            v = _prune(v)
            if v in (None, "", [], {}):
                continue
            out[k] = v
        return out
    if isinstance(value, list):
        return [p for p in (_prune(v) for v in value) if p not in (None, "", [], {})]
    return value


def compact_entity(entity: dict[str, Any], entity_type: str, strip_keys: set[str] = frozenset()):
    """Typed id first, relationships flattened to typed ids, empty/bookkeeping fields dropped."""
    out: dict[str, Any] = {"id": typed_id(entity_type, entity.get("entityId"))}
    for key, value in entity.items():
        if key in ("entityId", "entityType"):
            continue
        if key == "relationships":
            refs = [
                typed_id(r.get("entityRefType"), i)
                for r in value or []
                for i in r.get("entityRefIds") or []
            ]
            if refs:
                out["refs"] = refs
        elif key == "productRelationships":
            for rel in value or []:
                name = str(rel.get("relationshipType") or "related").lower()
                out.setdefault(name, []).extend(
                    typed_id("PRODUCT", i) for i in rel.get("productRefIds") or []
                )
        elif key == "serviceItems":
            out[key] = [compact_entity(s, "SERVICE_ITEM", strip_keys) for s in value or []]
        elif key == "attributeExtensions" and isinstance(value, dict):
            kept = {k: v for k, v in value.items() if k not in strip_keys}
            if kept:
                out[key] = kept
        else:
            out[key] = value
    return _prune(out)


def compact_state(state: dict[str, Any], strip_keys: set[str] = frozenset()) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for section in SECTION_ORDER:
        if state.get(section):
            etype = SECTION_TYPE[section]
            out[section] = [compact_entity(e, etype, strip_keys) for e in state[section]]
    ext = {k: v for k, v in (state.get("attributeExtensions") or {}).items() if k not in strip_keys}
    if _prune(ext):
        out["attributeExtensions"] = _prune(ext)
    return out


# ---------------------------------------------------------------- diffs between versions


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested dicts to dotted paths; lists of objects (e.g. ticket coupons) are
    flattened per element as ``coupons[1].couponStatus`` (1-based position)."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else k))
        return out
    if isinstance(value, list) and value and all(isinstance(x, dict) for x in value):
        out = {}
        for i, v in enumerate(value, 1):
            out.update(_flatten(v, f"{prefix}[{i}]"))
        return out
    return {prefix: value}


def _entities(state: dict[str, Any], strip_keys: set[str]) -> dict[str, dict[str, Any]]:
    """{typed id: flattened fields} for every entity incl. service items (notes excluded)."""
    out = {}
    for section in SECTION_ORDER:
        etype = SECTION_TYPE[section]
        for ent in state.get(section) or []:
            comp = compact_entity(ent, etype, strip_keys)
            items = comp.pop("serviceItems", [])
            out[comp["id"]] = _flatten({k: v for k, v in comp.items() if k != "id"})
            for si in items:
                si_id = si.pop("id")
                out[si_id] = _flatten(si)
                out[si_id]["_parent"] = comp["id"]
    return out


def diff_states(prev: dict[str, Any], cur: dict[str, Any], strip_keys: set[str] = frozenset()):
    """Return (changes, added) between two snapshots.

    changes: [{"entity", "field", "old", "new"}] for fields that changed or appeared
    added:   [{"entity", "parent"?}] for entities that did not exist before
    """
    before, after = _entities(prev, strip_keys), _entities(cur, strip_keys)
    changes, added = [], []
    for eid, fields in after.items():
        if eid not in before:
            entry = {"entity": eid}
            if "_parent" in fields:
                entry["parent"] = fields["_parent"]
            added.append(entry)
            continue
        old_fields = before[eid]
        for field, new in fields.items():
            if field == "_parent":
                continue
            old = old_fields.get(field)
            if old != new:
                changes.append({"entity": eid, "field": field, "old": old, "new": new})
    return changes, added


def notes_added(prev: dict[str, Any], cur: dict[str, Any]) -> list[dict[str, Any]]:
    seen = {n.get("entityId") for n in prev.get("orderNotes") or []}
    return [n for n in cur.get("orderNotes") or [] if n.get("entityId") not in seen]


# ---------------------------------------------------------------- rendering


def _v(value: Any) -> str:
    return "-" if value is None else (value if isinstance(value, str) else json.dumps(value))


def render(raw: dict[str, Any], strip_keys: set[str] = frozenset()) -> str:
    """Compact text view of an order: header, current state, change history."""
    snaps = snapshots(raw)
    first, (last_version, current) = snaps[0][1], snaps[-1]
    created = first.get("createdInfo") or {}
    header = (
        f"ORDER {first.get('orderId') or raw.get('orderId')} | owner {first.get('ownerCode')} "
        f"| point of sale {first.get('pointOfSale')} | created {created.get('dateTime')} "
        f"via {created.get('channelCode')} by {created.get('userId')} "
        f"| current version {last_version} | locked {bool(current.get('orderLockInd'))}"
    )
    lines = [
        header,
        "",
        f"CURRENT STATE (after version {last_version}):",
        json.dumps(compact_state(current, strip_keys), ensure_ascii=False, separators=(",", ":")),
        "",
        "CHANGE HISTORY:",
    ]
    lines.append(f"v{snaps[0][0]} {created.get('dateTime')} CREATE")
    for note in first.get("orderNotes") or []:
        lines.append(_note_line(note))
    for (_pv, prev), (ver, cur) in zip(snaps, snaps[1:], strict=False):
        when = (cur.get("lastModifiedInfo") or {}).get("dateTime")
        lines.append(f"v{ver} {when} MODIFY")
        if prev.get("orderLockInd") != cur.get("orderLockInd"):
            lines.append(
                f"  order.orderLockInd: {_v(prev.get('orderLockInd'))} -> "
                f"{_v(cur.get('orderLockInd'))}"
            )
        changes, added = diff_states(prev, cur, strip_keys)
        for a in added:
            lines.append(
                f"  + {a['entity']} added" + (f" to {a['parent']}" if "parent" in a else "")
            )
        for c in changes:
            lines.append(f"  {c['entity']}.{c['field']}: {_v(c['old'])} -> {_v(c['new'])}")
        for note in notes_added(prev, cur):
            lines.append(_note_line(note))
    return "\n".join(lines)


def _note_line(note: dict[str, Any]) -> str:
    return (
        f"  note {typed_id('ORDER_NOTE', note.get('entityId'))} [{note.get('noteType')}] "
        f"{note.get('timeStamp')} {note.get('userId')}: {note.get('noteContent')}"
    )
