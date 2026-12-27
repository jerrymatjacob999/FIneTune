"""Profile the structure of raw order JSON without revealing any values.

    airline-profile data/raw/orders.json --out docs/my_order_profile.md

Prints every field path (``[]`` marks list elements), the JSON types seen, and how many
records contain it. The output has no data values, so it is safe to share when writing an
adapter for your format.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from typing import Any

from .adapters import load_raw_records


def _walk(node: Any, path: str, types: dict, seen: set) -> None:
    kind = type(node).__name__
    if node is None:
        kind = "null"
    types[path].add(
        {
            "str": "string",
            "int": "number",
            "float": "number",
            "bool": "boolean",
            "dict": "object",
            "list": "array",
        }.get(kind, kind)
    )
    seen.add(path)
    if isinstance(node, dict):
        for k, v in node.items():
            _walk(v, f"{path}.{k}" if path else k, types, seen)
    elif isinstance(node, list):
        for v in node:
            _walk(v, f"{path}[]", types, seen)


def profile(records: list[dict[str, Any]]) -> list[tuple[str, list[str], int]]:
    types: dict[str, set] = defaultdict(set)
    presence: Counter = Counter()
    for rec in records:
        seen: set = set()
        _walk(rec, "", types, seen)
        presence.update(seen)
    rows = [(p, sorted(types[p]), presence[p]) for p in types if p]
    return sorted(rows, key=lambda r: r[0])


def to_markdown(rows: list[tuple[str, list[str], int]], n_records: int) -> str:
    lines = [
        f"# Order JSON profile ({n_records} records)",
        "",
        "| field path | types | present in records |",
        "|---|---|---|",
    ]
    for path, kinds, count in rows:
        lines.append(
            f"| `{path}` | {', '.join(kinds)} | {count} ({100 * count / n_records:.0f}%) |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("input", help="JSON/JSONL file or directory")
    p.add_argument("--out", default=None, help="Write the profile as Markdown here")
    args = p.parse_args(argv)

    records = load_raw_records(args.input)
    if not records:
        raise SystemExit("No records found")
    md = to_markdown(profile(records), len(records))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(md)
        print(f"Wrote profile of {len(records)} records to {args.out}")
    else:
        print(md)


if __name__ == "__main__":
    main()
