import copy
import json
import random
from pathlib import Path

import pytest

from finetune.airline.anonymize import Anonymizer
from finetune.airline.oneorder import diff_states, merge, render, snapshots
from finetune.airline.oneorder_build import (
    anonymize_record,
    build,
    conversations,
    load_dataset_dir,
    scenario_markers,
    stratified_split,
    task_items,
)
from finetune.airline.oneorder_tasks import TASKS, OrderView
from finetune.airline.scoring import score_answer
from finetune.data import IGNORE_INDEX, tokenize_record

FIXTURE = Path(__file__).parent / "fixtures" / "oneorder_sample.json"
LABEL = {
    "label": "CONTROL",
    "scenarioId": "N05",
    "category": "No fault (near-miss control)",
    "scenarioName": "Refund completed on time",
}


@pytest.fixture()
def raw():
    return json.loads(FIXTURE.read_text())


def test_merge_by_entity_id():
    base = {"items": [{"entityId": 1, "s": "A", "sub": [{"entityId": 1, "x": 1}]}]}
    delta = {
        "items": [
            {"entityId": 1, "s": "B", "sub": [{"entityId": 2, "x": 2}]},
            {"entityId": 2, "s": "C"},
        ]
    }
    out = merge(base, delta)
    assert [i["s"] for i in out["items"]] == ["B", "C"]
    assert [s["entityId"] for s in out["items"][0]["sub"]] == [1, 2]
    assert base["items"][0]["s"] == "A"  # input untouched


def test_snapshots_reconstruct_final_state(raw):
    snaps = snapshots(raw)
    assert [v for v, _ in snaps] == [1, 2, 3]
    final = snaps[-1][1]
    assert final["tickets"][0]["ticketStatus"] == "REFUNDED"
    assert final["tickets"][0]["ticketNumber"] == "1571234567890"  # kept from CREATE
    item = final["orderItems"][0]
    assert item["orderItemStatus"] == "CANCELLED"
    assert [s["entityId"] for s in item["serviceItems"]] == [1, 2, 3]
    assert len(final["orderNotes"]) == 2


def test_diff_between_versions(raw):
    (_, v1), (_, v2), (_, v3) = snapshots(raw)
    changes, added = diff_states(v1, v2)
    got = {(c["entity"], c["field"]): (c["old"], c["new"]) for c in changes}
    assert got[("OI1", "orderItemStatus")] == ("ACTIVE", "CANCELLED")
    assert got[("TKT1", "ticketStatus")] == ("ISSUED", "REFUND_PENDING")
    assert got[("PRD2", "attributeExtensions.cancelledInd")] == (None, True)
    assert added == []
    _changes, added = diff_states(v2, v3)
    assert {"entity": "SI3", "parent": "OI1"} in added and {"entity": "PRD4"} in added


def test_render_has_state_history_and_typed_refs(raw):
    text = render(raw)
    assert "CURRENT STATE (after version 3)" in text and "CHANGE HISTORY:" in text
    assert "TKT1.ticketStatus: REFUND_PENDING -> REFUNDED" in text
    assert '"refs":["IND1","PRD2"]' in text
    assert "orderSummary" not in text and "was refunded" not in text  # label never shown
    assert '"entityType"' not in text


def test_strip_keys_removes_fields_everywhere(raw):
    text = render(raw, strip_keys={"uniqueFingerprintInd"})
    assert "uniqueFingerprintInd" not in text
    assert "uniqueFingerprintInd" in render(raw)


def test_every_task_produces_answers_that_score_perfectly(raw):
    view = OrderView(raw, {**LABEL, "orderSummary": raw["orderSummary"]})
    items = task_items(view, random.Random(0), None)
    assert {name for name, _c, _i in items} == set(TASKS) - {
        "svc_segment_impact"
    }  # only segment cancelled
    for name, _cat, item in items:
        answer = item["answer"] if isinstance(item["answer"], str) else json.dumps(item["answer"])
        s = score_answer(answer, answer, item["answer_type"], item.get("facts"))
        assert s["exact"], name


def test_task_answers_follow_the_order(raw):
    view = OrderView(raw, LABEL)
    rng = random.Random(0)
    diag = TASKS["diag_outcome"][1](view, rng)[0]["answer"]
    assert diag == {
        "outcome": "NO_FAULT",
        "category": LABEL["category"],
        "scenario_id": "N05",
        "scenario": LABEL["scenarioName"],
    }
    tickets = TASKS["oo_tickets"][1](view, rng)[0]["answer"]
    assert tickets[0]["status"] == "REFUNDED" and tickets[0]["coupons"] == [
        {"flight": "AX100", "status": "OPEN"}
    ]
    history = {}
    for _ in range(30):
        for item in TASKS["ver_status_history"][1](view, random.Random(_)):
            history[item["question"].split()[4]] = item["answer"]
    assert history["TKT1"] == [
        {"version": 1, "status": "ISSUED"},
        {"version": 2, "status": "REFUND_PENDING"},
        {"version": 3, "status": "REFUNDED"},
    ]


def test_anonymization_covers_fields_notes_and_summary(raw):
    rec = anonymize_record(
        {"file": "f", "raw": raw, "label": {**LABEL, "orderSummary": raw["orderSummary"]}},
        Anonymizer("salt"),
    )
    text = json.dumps(rec)
    for secret in (
        "Asha",
        "Rao",
        "asha.rao@mail.test",
        "9876543210",
        "1571234567890",
        "AX123456789",
        "PR1001",
        "X12345",
    ):
        assert secret not in text, secret
    view = OrderView(rec["raw"], rec["label"])
    name = view.pax_name("IND1")
    assert name.split()[0] in rec["label"]["orderSummary"]  # same pseudonym in summary
    assert snapshots(rec["raw"])[-1][1]["tickets"][0]["ticketStatus"] == "REFUNDED"


def test_conversation_keeps_summary_after_diagnosis(raw):
    view = OrderView(raw, {**LABEL, "orderSummary": raw["orderSummary"]})
    for seed in range(20):
        rng = random.Random(seed)
        conv = conversations(render(raw), view, task_items(view, rng, None), rng, 10**9)[0]
        assert conv["tasks"].index("diag_outcome") < conv["tasks"].index("diag_summary")
        assert conv["messages"][1]["content"].startswith("ORDER TEST_ORD_1")
        assert sum(m["role"] == "assistant" for m in conv["messages"]) == len(conv["tasks"])


def test_conversation_splits_on_budget(raw):
    view = OrderView(raw, LABEL)
    rng = random.Random(0)
    items = task_items(view, rng, None)
    convs = conversations(render(raw), view, items, rng, len(render(raw)) + 3000)
    assert len(convs) > 1
    assert sum(len(c["tasks"]) for c in convs) == len(items)


class CharTokenizer:
    eos_token_id = 0
    bos_token_id = None
    chat_template = None

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_multi_turn_tokenization_trains_every_answer():
    record = {
        "messages": [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "B2"},
        ]
    }
    out = tokenize_record(record, CharTokenizer(), 10**6)
    learned = "".join(
        chr(t) if t else "|"
        for t, lab in zip(out["input_ids"], out["labels"], strict=True)
        if lab != IGNORE_INDEX
    )
    assert learned == "A1\n|B2\n|"
    assert "Q" not in learned and "S" not in learned


def make_dataset(tmp_path, raw, n_per=4):
    (tmp_path / "orders").mkdir()
    rows = ["file,orderId,label,scenarioId,category,scenarioName,orderSummary"]
    for scen, lab in (("A1", "FAILURE"), ("N01", "CONTROL")):
        for i in range(n_per):
            r = copy.deepcopy(raw)
            if scen == "A1":  # a field only this scenario has
                r["changeGroup"][0]["changeOperationGroup"][1]["changeOperation"][0]["new"][
                    "order"
                ]["products"][0]["attributeExtensions"]["onlyA1Ind"] = True
            name = f"{scen}_{i}.json"
            (tmp_path / "orders" / name).write_text(json.dumps(r))
            rows.append(
                f'{name},O{i},{lab},{scen},Cat {scen},Scenario {scen},"Summary {scen} AX100"'
            )
    (tmp_path / "order_index.csv").write_text("\n".join(rows) + "\n")


def test_build_end_to_end(tmp_path, raw):
    (tmp_path / "in").mkdir()
    make_dataset(tmp_path / "in", raw)
    records = load_dataset_dir(tmp_path / "in")
    assert len(records) == 8 and records[0]["label"]["scenarioId"]
    splits = stratified_split(records, 0.25, 0.25, 1)
    for split in splits.values():  # every scenario in every split
        assert {records[i]["label"]["scenarioId"] for i in split} == {"A1", "N01"}
    assert "onlyA1Ind" in scenario_markers(records, splits["train"])

    stats = build(records, tmp_path / "out", val=0.25, test=0.25, salt="s", strip_markers=True)
    assert "onlyA1Ind" in stats["stripped_marker_keys"]
    text = "".join((tmp_path / "out" / f"{s}.jsonl").read_text() for s in ("train", "val", "test"))
    assert "onlyA1Ind" not in text and "Asha" not in text
    test_recs = [
        json.loads(line) for line in (tmp_path / "out" / "test.jsonl").read_text().splitlines()
    ]
    assert all(len(r["messages"]) == 3 for r in test_recs)
    train_recs = [
        json.loads(line) for line in (tmp_path / "out" / "train.jsonl").read_text().splitlines()
    ]
    assert all(r["task"] == "conversation" and len(r["messages"]) > 3 for r in train_recs)


def test_non_travelling_contact_name_is_pseudonymized(raw):
    contact = raw["changeGroup"][0]["changeOperationGroup"][0]["changeOperation"][0]["new"][
        "order"
    ]["contacts"][0]
    contact["fullName"] = "Vikram Mehta"  # booker who is not one of the individuals
    rec = anonymize_record({"file": "f", "raw": raw, "label": {}}, Anonymizer("salt"))
    text = json.dumps(rec)
    assert "Vikram" not in text and "Mehta" not in text


def test_order_larger_than_budget_is_not_repeated(raw):
    view = OrderView(raw, LABEL)
    rng = random.Random(0)
    convs = conversations(render(raw), view, task_items(view, rng, None), rng, 100)
    assert len(convs) == 1 and convs[0]["tasks"] == ["diag_outcome"]
