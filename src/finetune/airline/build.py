"""Build train/val/test datasets from airline orders.

    airline-build-data --input data/raw/orders.json --adapter adapters/my_oms.py:adapt \
                       --out data/airline

Steps: load raw JSON -> (optionally group event rows per order) -> adapt to the canonical
model -> pseudonymize personal data -> split by ORDER into train/val/test (no order appears
in two splits) -> generate task examples -> write JSONL files and stats.json.
"""

from __future__ import annotations

import argparse
import json
import random
import secrets
from collections import Counter
from pathlib import Path
from typing import Any

from .adapters import adapt_order, get_adapter, group_records, load_raw_records
from .anonymize import Anonymizer
from .tasks import TASKS, make_examples, serialize_order


def split_orders(n: int, val: float, test: float, seed: int) -> dict[str, list[int]]:
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    n_test = round(n * test)
    n_val = round(n * val)
    return {
        "test": idx[:n_test],
        "val": idx[n_test : n_test + n_val],
        "train": idx[n_test + n_val :],
    }


def build(
    records: list[dict[str, Any]],
    adapter_spec: str = "canonical",
    out_dir: str | Path = "data/airline",
    view: str = "canonical",
    val: float = 0.1,
    test: float = 0.1,
    seed: int = 42,
    tasks: list[str] | None = None,
    train_variants: int = 1,
    anonymize: bool = True,
    salt: str | None = None,
) -> dict[str, Any]:
    adapter = get_adapter(adapter_spec)
    anon = Anonymizer(salt or secrets.token_hex(16)) if anonymize else None
    orders, raws, errors = [], [], Counter()
    for raw in records:
        try:
            order = adapt_order(raw, adapter)
        except Exception as e:  # keep going; report what failed
            errors[f"{type(e).__name__}: {e}"[:200]] += 1
            continue
        if anon is not None:
            order, replacements = anon.anonymize_order(order)
            if view == "raw":
                raw = anon.scrub_raw(raw, replacements)
        orders.append(order)
        raws.append(raw)
    if not orders:
        raise SystemExit(f"No orders could be adapted. Errors: {dict(errors)}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    splits = split_orders(len(orders), val, test, seed)
    stats: dict[str, Any] = {
        "orders_in": len(records),
        "orders_adapted": len(orders),
        "adapter_errors": dict(errors.most_common(20)),
        "view": view,
        "anonymized": anonymize,
        "splits": {},
    }
    for split, indices in splits.items():
        rng = random.Random(f"{seed}-{split}")
        variants = train_variants if split == "train" else 1
        examples = []
        for i in indices:
            raw_view = (
                json.dumps(raws[i], ensure_ascii=False, separators=(",", ":"))
                if view == "raw"
                else None
            )
            for _ in range(variants):
                examples.extend(make_examples(orders[i], rng, tasks, raw_view))
        rng.shuffle(examples)
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        chars = sorted(sum(len(m["content"]) for m in ex["messages"]) for ex in examples) or [0]
        stats["splits"][split] = {
            "orders": len(indices),
            "examples": len(examples),
            "examples_by_task": dict(sorted(Counter(e["task"] for e in examples).items())),
            "chars_p50": chars[len(chars) // 2],
            "chars_p95": chars[int(len(chars) * 0.95)],
            "chars_max": chars[-1],
        }
    with open(out / "orders_canonical.jsonl", "w", encoding="utf-8") as f:
        for split, indices in splits.items():
            for i in indices:
                f.write(json.dumps({"split": split, "order": orders[i]}, ensure_ascii=False) + "\n")
    stats["note"] = (
        "chars_* are prompt+answer characters; JSON is roughly 3 characters per "
        "token, so set data.max_length accordingly (over-length examples are dropped "
        "at training time)."
    )
    stats["order_chars_p50"] = sorted(len(serialize_order(o)) for o in orders)[len(orders) // 2]
    with open(out / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--input", required=True, help="JSON/JSONL file or directory of order data")
    p.add_argument(
        "--adapter",
        default="canonical",
        help="'canonical', 'path/to/file.py:func' or 'module:func'",
    )
    p.add_argument(
        "--group-by",
        default=None,
        help="If each record is one history event, group rows by this (dotted) "
        "order-id field before adapting",
    )
    p.add_argument("--out", default="data/airline")
    p.add_argument(
        "--view",
        choices=["canonical", "raw"],
        default="canonical",
        help="Show the model the canonical JSON (default) or your raw order JSON",
    )
    p.add_argument("--val", type=float, default=0.1)
    p.add_argument("--test", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        choices=sorted(TASKS),
        help="Subset of tasks (default: all)",
    )
    p.add_argument(
        "--train-variants",
        type=int,
        default=1,
        help="Generate N passes of tasks per training order (different random "
        "questions/targets each pass)",
    )
    p.add_argument(
        "--no-anonymize",
        action="store_true",
        help="Skip pseudonymization (only for data with no personal information)",
    )
    p.add_argument(
        "--salt",
        default=None,
        help="Pseudonymization salt; random if omitted (pseudonyms not reproducible)",
    )
    args = p.parse_args(argv)

    records = load_raw_records(args.input)
    if args.group_by:
        records = group_records(records, args.group_by)
    stats = build(
        records,
        args.adapter,
        args.out,
        args.view,
        args.val,
        args.test,
        args.seed,
        args.tasks,
        args.train_variants,
        not args.no_anonymize,
        args.salt,
    )
    print(json.dumps({k: v for k, v in stats.items() if k != "splits"}, indent=2))
    for split, s in stats["splits"].items():
        print(
            f"{split:5s}: {s['orders']} orders -> {s['examples']} examples "
            f"(chars p50={s['chars_p50']}, p95={s['chars_p95']}, max={s['chars_max']})"
        )


if __name__ == "__main__":
    main()
