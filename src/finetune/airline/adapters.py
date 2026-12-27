"""Load raw order files and map them to the canonical order model.

An adapter is any callable ``adapt(raw: dict) -> dict`` returning a canonical order
(see schema.py). Pass one to the dataset builder as:

* ``canonical``                         records already in canonical form
* ``adapters/my_oms.py:adapt``          a function in a Python file
* ``mypackage.adapters:adapt``          a function in an importable module
"""

from __future__ import annotations

import importlib
import importlib.util
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .schema import normalize_order

Adapter = Callable[[dict[str, Any]], dict[str, Any]]

WRAPPER_KEYS = ("orders", "data", "items", "results", "records")


def canonical(raw: dict[str, Any]) -> dict[str, Any]:
    return raw


ADAPTERS: dict[str, Adapter] = {"canonical": canonical}


def get_adapter(spec: str) -> Adapter:
    """Resolve an adapter name or ``path.py:func`` / ``module:func`` spec."""
    if spec in ADAPTERS:
        return ADAPTERS[spec]
    if ":" not in spec:
        raise ValueError(
            f"Unknown adapter {spec!r}; use one of {sorted(ADAPTERS)} or 'file.py:func'"
        )
    target, func = spec.rsplit(":", 1)
    if target.endswith(".py"):
        module_spec = importlib.util.spec_from_file_location(Path(target).stem, target)
        if module_spec is None or module_spec.loader is None:
            raise ValueError(f"Cannot load adapter file {target}")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    return getattr(module, func)


def adapt_order(raw: dict[str, Any], adapter: Adapter) -> dict[str, Any]:
    return normalize_order(adapter(raw))


# ---------------------------------------------------------------- raw file loading


def _records_from_json(obj: Any) -> list[dict[str, Any]]:
    if isinstance(obj, list):
        return [r for r in obj if isinstance(r, dict)]
    if isinstance(obj, dict):
        for key in WRAPPER_KEYS:
            if isinstance(obj.get(key), list):
                return [r for r in obj[key] if isinstance(r, dict)]
        return [obj]
    return []


def load_raw_records(path: str | Path) -> list[dict[str, Any]]:
    """Load records from a .json file (array, wrapper object or single object), a .jsonl
    file, or a directory of such files (searched recursively)."""
    path = Path(path)
    if path.is_dir():
        records: list[dict[str, Any]] = []
        for f in sorted(path.rglob("*")):
            if f.suffix.lower() in (".json", ".jsonl"):
                records.extend(load_raw_records(f))
        return records
    if path.suffix.lower() == ".jsonl":
        with open(path, encoding="utf-8") as fh:
            return [r for line in fh if line.strip() for r in _records_from_json(json.loads(line))]
    with open(path, encoding="utf-8") as fh:
        return _records_from_json(json.load(fh))


def get_path(record: dict[str, Any], dotted: str) -> Any:
    node: Any = record
    for part in dotted.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


def group_records(records: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    """Group event-level records (one row per history event) into one record per order:
    ``{"order_id": <key value>, "events": [rows in file order]}``."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        value = get_path(rec, key)
        if value is None:
            continue
        groups.setdefault(str(value), []).append(rec)
    return [{"order_id": k, "events": v} for k, v in groups.items()]
