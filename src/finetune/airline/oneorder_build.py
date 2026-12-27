"""Build train/val/test data from ONE Order change-log orders with scenario labels.

    airline-build-oneorder --input data/raw/order_histories_1000 --out data/oneorder

Input: a folder with ``orders/*.json`` (one order per file) and ``order_index.csv`` (columns
file, label, scenarioId, category, scenarioName, orderSummary, ...). Without an index, only
the structure tasks are built.

Output:
    train.jsonl  one multi-turn conversation per order and variant: the rendered order once,
                 then ~15 question/answer turns (diagnosis, structure, history, servicing).
                 Training learns from every assistant turn, so the long order is paid once.
    val.jsonl    same format, held-out orders (for eval loss during training)
    test.jsonl   held-out orders, ONE question per record, for airline-eval scoring
    stats.json   counts, lengths, scenario split, stripped marker fields

Orders are split per scenario (stratified), so every scenario appears in train, val and test.
The orderSummary is never shown to the model; it is only the answer of diag_summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import secrets
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .anonymize import Anonymizer
from .oneorder import render, versions
from .oneorder_tasks import SYSTEM_PROMPT, TASKS, OrderView
from .tasks import format_answer

CHARS_PER_TOKEN = 3.0  # rough figure for this JSON-heavy text; used for estimates only


# ---------------------------------------------------------------- loading


def load_dataset_dir(path: str | Path) -> list[dict[str, Any]]:
    """Return [{"file", "raw", "label"}] for every order JSON under ``path``."""
    path = Path(path)
    index_file = path / "order_index.csv"
    index = {}
    if index_file.exists():
        with open(index_file, encoding="utf-8") as f:
            index = {row["file"]: row for row in csv.DictReader(f)}
    order_dir = path / "orders" if (path / "orders").is_dir() else path
    out = []
    for f in sorted(order_dir.glob("*.json")):
        with open(f, encoding="utf-8") as fh:
            raw = json.load(fh)
        label = dict(index.get(f.name, {}))
        if raw.get("orderSummary") and not label.get("orderSummary"):
            label["orderSummary"] = raw["orderSummary"]
        out.append({"file": f.name, "raw": raw, "label": label})
    return out


# ---------------------------------------------------------------- privacy


def _pii(raw: dict[str, Any]) -> list[tuple[str, str]]:
    """(field kind, value) pairs of personal data found in any version of the order."""
    found = []
    for v in versions(raw):
        for order in (v["new"], v["old"]):
            for ind in order.get("individuals") or []:
                for key, kind in (
                    ("givenName", "given_name"),
                    ("surname", "surname"),
                    ("surnameEnglish", "surname"),
                    ("profileId", "profile_id"),
                ):
                    if ind.get(key):
                        found.append((kind, ind[key]))
                for acc in ind.get("loyaltyProgramAccount") or []:
                    if acc.get("accountNumber"):
                        found.append(("loyalty_number", acc["accountNumber"]))
                for doc in ind.get("travelDocument") or []:
                    if doc.get("documentNumber"):
                        found.append(("document_number", doc["documentNumber"]))
            for con in order.get("contacts") or []:
                # The contact may be someone who is not travelling (e.g. a parent booking for
                # the family), so their name words are pseudonymized in their own right.
                words = str(con.get("fullName") or "").split()
                found += [("given_name", w) for w in words[:-1]]
                found += [("surname", w) for w in words[-1:]]
                for e in con.get("emailAddress") or []:
                    if e.get("emailAddress"):
                        found.append(("email", e["emailAddress"]))
                for p in con.get("phone") or []:
                    if p.get("phoneNumber"):
                        found.append(("phone", p["phoneNumber"]))
            for t in order.get("tickets") or []:
                if t.get("ticketNumber"):
                    found.append(("doc_id", t["ticketNumber"]))
            for p in order.get("paymentFunctions") or []:
                if p.get("authorizationCode"):
                    found.append(("auth_code", p["authorizationCode"]))
    return found


def anonymize_record(rec: dict[str, Any], anon: Anonymizer) -> dict[str, Any]:
    repl = {}
    for kind, value in _pii(rec["raw"]):
        value = str(value)
        if len(value) >= 2:
            repl[value] = anon.pseudonym(kind, value)
    raw = json.loads(anon.scrub_text(json.dumps(rec["raw"], ensure_ascii=False), repl))
    label = dict(rec["label"])
    if label.get("orderSummary"):
        label["orderSummary"] = anon.scrub_text(label["orderSummary"], repl)
    return {**rec, "raw": raw, "label": label}


# ---------------------------------------------------------------- splitting and markers


def stratified_split(records, val: float, test: float, seed: int) -> dict[str, list[int]]:
    by_scenario = defaultdict(list)
    for i, rec in enumerate(records):
        by_scenario[rec["label"].get("scenarioId") or "UNLABELLED"].append(i)
    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}
    for key in sorted(by_scenario):
        idx = by_scenario[key][:]
        rng.shuffle(idx)
        n_test = max(1, round(len(idx) * test)) if test > 0 and len(idx) >= 3 else 0
        n_val = max(1, round(len(idx) * val)) if val > 0 and len(idx) >= 3 else 0
        splits["test"] += idx[:n_test]
        splits["val"] += idx[n_test : n_test + n_val]
        splits["train"] += idx[n_test + n_val :]
    return splits


def extension_keys(raw: dict[str, Any]) -> set[str]:
    keys: set[str] = set()

    def walk(x):
        if isinstance(x, dict):
            for k, val in x.items():
                if k == "attributeExtensions" and isinstance(val, dict):
                    keys.update(val)
                walk(val)
        elif isinstance(x, list):
            for val in x:
                walk(val)

    walk(raw.get("changeGroup"))
    return keys


def scenario_markers(records, train_idx: list[int]) -> set[str]:
    """attributeExtensions keys that occur in exactly one scenario within the training
    orders: likely generator fingerprints rather than general order data."""
    seen = defaultdict(set)
    for i in train_idx:
        scenario = records[i]["label"].get("scenarioId")
        for key in extension_keys(records[i]["raw"]):
            seen[key].add(scenario)
    return {k for k, scenarios in seen.items() if len(scenarios) == 1}


# ---------------------------------------------------------------- examples


def task_items(view: OrderView, rng: random.Random, tasks: list[str] | None):
    items = []
    for name in tasks or list(TASKS):
        category, fn = TASKS[name]
        for item in fn(view, rng):
            items.append((name, category, item))
    return items


def single_turn_records(order_text: str, view: OrderView, items) -> list[dict[str, Any]]:
    out = []
    for name, category, item in items:
        out.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"{order_text}\n\n{item['question']}"},
                    {
                        "role": "assistant",
                        "content": format_answer(item["answer"], item["answer_type"]),
                    },
                ],
                "task": name,
                "category": category,
                "answer_type": item["answer_type"],
                "order_id": view.order_id,
                "facts": item.get("facts", []),
                "scenario_id": view.label.get("scenarioId"),
            }
        )
    return out


def conversations(
    order_text: str, view: OrderView, items, rng: random.Random, max_chars: int
) -> list[dict[str, Any]]:
    """Pack the Q/A turns of one order into as few conversations as fit ``max_chars``."""
    items = items[:]
    rng.shuffle(items)
    # The written summary reveals the diagnosis, so it must never precede it.
    names = [n for n, _c, _i in items]
    if "diag_outcome" in names and "diag_summary" in names:
        a, b = names.index("diag_outcome"), names.index("diag_summary")
        if b < a:
            items[a], items[b] = items[b], items[a]
    base = len(SYSTEM_PROMPT) + len(order_text)
    if base > max_chars:
        # The order alone fills the budget: one conversation with the diagnosis only, rather
        # than repeating a huge order once per question.
        diag = [e for e in items if e[0] == "diag_outcome"]
        items = diag or items[:1]
    convs, current, size = [], [], base
    for entry in items:
        _name, _cat, item = entry
        turn = len(item["question"]) + len(format_answer(item["answer"], item["answer_type"])) + 40
        if current and size + turn > max_chars:
            convs.append(current)
            current, size = [], base
        current.append(entry)
        size += turn
    if current:
        convs.append(current)
    out = []
    for conv in convs:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for k, (_name, _cat, item) in enumerate(conv):
            content = f"{order_text}\n\n{item['question']}" if k == 0 else item["question"]
            messages.append({"role": "user", "content": content})
            messages.append(
                {"role": "assistant", "content": format_answer(item["answer"], item["answer_type"])}
            )
        out.append(
            {
                "messages": messages,
                "task": "conversation",
                "category": "conversation",
                "answer_type": "conversation",
                "order_id": view.order_id,
                "facts": [],
                "tasks": [n for n, _c, _i in conv],
                "scenario_id": view.label.get("scenarioId"),
            }
        )
    return out


def build(
    records,
    out_dir="data/oneorder",
    val=0.1,
    test=0.1,
    seed=42,
    train_variants=2,
    tasks=None,
    strip_markers=False,
    anonymize=True,
    salt=None,
    max_chars=36000,
):
    if anonymize:
        anon = Anonymizer(salt or secrets.token_hex(16))
        records = [anonymize_record(r, anon) for r in records]
    splits = stratified_split(records, val, test, seed)
    strip = scenario_markers(records, splits["train"]) if strip_markers else set()

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {
        "orders": len(records),
        "anonymized": anonymize,
        "max_chars": max_chars,
        "stripped_marker_keys": sorted(strip),
        "splits": {},
    }
    for split, indices in splits.items():
        rng = random.Random(f"{seed}-{split}")
        examples = []
        oversized = 0
        for i in indices:
            rec = records[i]
            view = OrderView(rec["raw"], rec["label"], strip)
            order_text = render(rec["raw"], strip)
            oversized += len(SYSTEM_PROMPT) + len(order_text) > max_chars
            if split == "test":
                examples += single_turn_records(order_text, view, task_items(view, rng, tasks))
            else:
                for _ in range(train_variants if split == "train" else 1):
                    examples += conversations(
                        order_text, view, task_items(view, rng, tasks), rng, max_chars
                    )
        rng.shuffle(examples)
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        chars = sorted(sum(len(m["content"]) for m in ex["messages"]) for ex in examples) or [0]
        tasks_count = Counter(t for ex in examples for t in ex.get("tasks", [ex["task"]]))
        stats["splits"][split] = {
            "orders": len(indices),
            "records": len(examples),
            "orders_over_budget": oversized if split != "test" else 0,
            "scenarios": len({records[i]["label"].get("scenarioId") for i in indices}),
            "chars_p50": chars[len(chars) // 2],
            "chars_p95": chars[int(len(chars) * 0.95)],
            "chars_max": chars[-1],
            "est_tokens_total": int(sum(chars) / CHARS_PER_TOKEN),
            "task_turns": dict(sorted(tasks_count.items())),
        }
    with open(out / "split_orders.json", "w", encoding="utf-8") as f:
        json.dump(
            {s: sorted(records[i]["file"] for i in idx) for s, idx in splits.items()}, f, indent=1
        )
    with open(out / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--input", required=True, help="Folder with orders/ and order_index.csv")
    p.add_argument("--out", default="data/oneorder")
    p.add_argument("--val", type=float, default=0.1)
    p.add_argument("--test", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--train-variants",
        type=int,
        default=2,
        help="Conversations per training order, each with different random "
        "targets and question order (default 2)",
    )
    p.add_argument("--tasks", nargs="*", default=None, choices=sorted(TASKS))
    p.add_argument(
        "--strip-scenario-markers",
        action="store_true",
        help="Remove attributeExtensions keys that occur in only one scenario of "
        "the training orders, so the model cannot shortcut on them",
    )
    p.add_argument(
        "--max-chars",
        type=int,
        default=36000,
        help="Character budget per training conversation (~12k tokens)",
    )
    p.add_argument("--no-anonymize", action="store_true")
    p.add_argument("--salt", default=None)
    args = p.parse_args(argv)

    stats = build(
        load_dataset_dir(args.input),
        args.out,
        args.val,
        args.test,
        args.seed,
        args.train_variants,
        args.tasks,
        args.strip_scenario_markers,
        not args.no_anonymize,
        args.salt,
        args.max_chars,
    )
    print(f"orders: {stats['orders']} | stripped marker keys: {len(stats['stripped_marker_keys'])}")
    for split, s in stats["splits"].items():
        print(
            f"{split:5s}: {s['orders']} orders, {s['scenarios']} scenarios -> {s['records']} "
            f"records (chars p50={s['chars_p50']}, p95={s['chars_p95']}, max={s['chars_max']}; "
            f"~{s['est_tokens_total'] / 1e6:.1f}M tokens)"
            + (
                f"; {s['orders_over_budget']} orders larger than --max-chars got the "
                "diagnosis question only"
                if s["orders_over_budget"]
                else ""
            )
        )


if __name__ == "__main__":
    main()
