import json
import random

import pytest

from finetune.airline.adapters import adapt_order, get_adapter, group_records, load_raw_records
from finetune.airline.anonymize import Anonymizer
from finetune.airline.build import build
from finetune.airline.schema import normalize_order, payment_summary, validate_order
from finetune.airline.schema_profile import profile, to_markdown
from finetune.airline.scoring import score_answer
from finetune.airline.synthetic import generate_orders
from finetune.airline.tasks import TASKS, corrupt, make_examples, serialize_order


@pytest.fixture(scope="module")
def orders():
    return [normalize_order(o) for o in generate_orders(60, seed=3)]


def test_synthetic_orders_are_consistent(orders):
    # Only orders left with a pending payment may show issues (unpaid, hence unticketed).
    for o in orders:
        assert set(validate_order(o)) <= {"UNPAID_BALANCE", "MISSING_TICKET"}, o["order_id"]
    assert any(o["status"] == "CANCELLED" for o in generate_orders(200, seed=1))


def test_cancelled_order_is_settled():
    for o in generate_orders(300, seed=5):
        o = normalize_order(o)
        if o["status"] == "CANCELLED":
            assert payment_summary(o)["balance_due"] == 0.0


def test_corruption_is_detected(orders):
    rng = random.Random(0)
    detected = 0
    for o in orders:
        bad = corrupt(o, rng)
        if bad is not None:
            assert validate_order(bad) != validate_order(o)
            detected += 1
    assert detected == len(orders)


def test_every_task_produces_examples(orders):
    rng = random.Random(0)
    produced = {r["task"] for o in orders for r in make_examples(o, rng)}
    assert produced == set(TASKS)


def test_gold_answers_score_perfectly(orders):
    rng = random.Random(1)
    for o in orders[:20]:
        for rec in make_examples(o, rng):
            gold = rec["messages"][-1]["content"]
            s = score_answer(gold, gold, rec["answer_type"], rec["facts"])
            assert s["exact"], (rec["task"], gold)


def test_scoring_partial_and_tolerant():
    gold = json.dumps({"a": 1, "b": 2})
    assert score_answer('```json\n{"b": 2, "a": 1}\n```', gold, "json")["exact"]
    partial = score_answer('Here you go: {"a": 1, "b": 3}', gold, "json")
    assert partial["valid"] and not partial["exact"] and 0 < partial["f1"] < 1
    assert not score_answer("not json", gold, "json")["valid"]
    assert score_answer("The total is 1,234.50 EUR.", "1234.50 EUR", "money")["exact"]
    assert not score_answer("1234.50 USD", "1234.50 EUR", "money")["exact"]


def test_anonymizer_removes_personal_data(orders):
    anon = Anonymizer("salt")
    for o in orders[:20]:
        a, repl = anon.anonymize_order(o)
        text = serialize_order(a)
        for pax in o["passengers"]:
            for field in ("given_name", "surname", "email", "phone"):
                if pax.get(field):
                    assert pax[field] not in text
        for doc in o["documents"]:
            assert doc["doc_id"] not in text
        assert o["order_id"] not in text
        # Document numbers mentioned in history descriptions follow their pseudonyms.
        doc_ids = {d["doc_id"] for d in a["documents"]}
        for e in a["history"]:
            if e["type"] == "DOCUMENT_ISSUED":
                assert e["description"].split()[1] in doc_ids
        # Structure (and thus every computed answer) is unchanged apart from identifiers.
        assert validate_order(a) == validate_order(o)
        assert anon.anonymize_order(o)[0] == a  # deterministic


def test_scrub_raw_redacts_unmapped_contact_data():
    anon = Anonymizer("s")
    raw = {"note": "call +44 20 7946 0958 or mail jane.doe@corp.com, card 4111 1111 1111 1111"}
    out = json.dumps(anon.scrub_raw(raw, {}))
    assert "7946" not in out and "jane.doe" not in out and "4111" not in out


def test_build_splits_by_order(tmp_path, orders):
    stats = build(orders, out_dir=tmp_path, salt="x", val=0.2, test=0.2)
    ids = {}
    for split in ("train", "val", "test"):
        with open(tmp_path / f"{split}.jsonl") as f:
            ids[split] = {json.loads(line)["order_id"] for line in f}
        assert stats["splits"][split]["examples"] > 0
    assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"])
    assert not (ids["val"] & ids["test"])
    assert stats["orders_adapted"] == len(orders)


EXAMPLE_RAW = {
    "orderId": "AB12CD",
    "ownerCode": "XA",
    "orderStatus": "OPENED",
    "currencyCode": "EUR",
    "creationDateTime": "2025-03-01T10:00:00",
    "salesChannel": "WEB",
    "totalPrice": {"amount": 330.0},
    "travelers": [
        {
            "travelerId": "T1",
            "ptc": "ADT",
            "firstName": "Priya",
            "lastName": "Menon",
            "contact": {"email": "priya@mail.test", "phone": "+919800000000"},
        }
    ],
    "segments": [
        {
            "segmentKey": "S1",
            "marketingCarrier": "XA",
            "flightNumber": "101",
            "dep": {"airport": "COK", "dateTime": "2025-04-01T08:00:00"},
            "arr": {"airport": "DXB", "dateTime": "2025-04-01T10:30:00"},
            "segmentStatus": "CONFIRMED",
        }
    ],
    "orderItems": [
        {
            "orderItemId": "OI1",
            "productType": "AIR",
            "statusCode": "ACTIVE",
            "price": {
                "baseAmount": 280.0,
                "taxes": [{"taxCode": "IN", "amount": 20.0}],
                "totalAmount": 300.0,
            },
            "services": [
                {
                    "serviceId": "SV1",
                    "travelerRef": "T1",
                    "segmentRefs": ["S1"],
                    "status": "CONFIRMED",
                    "name": "Flight",
                }
            ],
        },
        {
            "orderItemId": "OI2",
            "productType": "SEAT",
            "statusCode": "ACTIVE",
            "price": {"baseAmount": 30.0, "taxes": [], "totalAmount": 30.0},
            "services": [
                {
                    "serviceId": "SV2",
                    "travelerRef": "T1",
                    "segmentRefs": ["S1"],
                    "status": "CONFIRMED",
                    "name": "Seat 3A",
                }
            ],
        },
    ],
    "payments": [
        {
            "paymentId": "P1",
            "kind": "SALE",
            "method": "CARD",
            "amount": 330.0,
            "status": "SUCCESS",
            "dateTime": "2025-03-01T10:01:00",
        }
    ],
    "tickets": [
        {
            "number": "9011234567890",
            "docType": "TICKET",
            "travelerRef": "T1",
            "orderItemRefs": ["OI1"],
            "status": "ISSUED",
        },
        {
            "number": "9019876543210",
            "docType": "EMD",
            "travelerRef": "T1",
            "orderItemRefs": ["OI2"],
            "status": "ISSUED",
        },
    ],
    "orderHistory": [
        {
            "eventId": "E1",
            "eventDateTime": "2025-03-01T10:00:00",
            "eventType": "CREATE",
            "actorType": "CUSTOMER",
            "remarks": "Created by Priya Menon",
        },
        {
            "eventId": "E2",
            "eventDateTime": "2025-03-01T10:01:00",
            "eventType": "PAY",
            "amount": 330.0,
        },
    ],
}


def test_example_adapter_maps_to_valid_order():
    adapter = get_adapter("adapters/example_order_history_adapter.py:adapt")
    order = adapt_order(EXAMPLE_RAW, adapter)
    assert validate_order(order) == []
    assert order["history"][0]["type"] == "ORDER_CREATED"
    anon_order, repl = Anonymizer("k").anonymize_order(order)
    assert "Priya" not in serialize_order(anon_order)
    raw = Anonymizer("k").scrub_raw(EXAMPLE_RAW, repl)
    text = json.dumps(raw)
    assert "Priya" not in text and "9011234567890" not in text and "priya@" not in text


def test_raw_view_build(tmp_path):
    build(
        [EXAMPLE_RAW] * 1,
        "adapters/example_order_history_adapter.py:adapt",
        tmp_path,
        view="raw",
        val=0,
        test=0,
        salt="z",
    )
    with open(tmp_path / "train.jsonl") as f:
        recs = [json.loads(line) for line in f]
    assert recs and all("orderItems" in r["messages"][1]["content"] for r in recs)
    assert all("Priya" not in json.dumps(r) for r in recs)


def test_load_and_group_records(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"orders": [{"id": 1}, {"id": 2}]}))
    (tmp_path / "b.jsonl").write_text('{"oid": "X", "e": 1}\n{"oid": "X", "e": 2}\n{"oid": "Y"}\n')
    records = load_raw_records(tmp_path)
    assert len(records) == 5
    grouped = group_records(records, "oid")
    assert {g["order_id"]: len(g["events"]) for g in grouped} == {"X": 2, "Y": 1}


def test_profile_has_no_values():
    rows = profile([EXAMPLE_RAW])
    md = to_markdown(rows, 1)
    assert "`travelers[].firstName`" in md and "Priya" not in md


def test_spread_sample_covers_whole_list():
    from finetune.airline.evaluate import spread_sample

    rows = list(range(100))
    assert spread_sample(rows, 4) == [0, 25, 50, 75]
    assert spread_sample(rows, 500) == rows
    assert spread_sample(rows, None) == rows
