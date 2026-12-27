"""Score model answers against gold answers produced by the task generators."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

NUMBER_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def extract_json(text: str) -> Any:
    """Parse JSON from model output, tolerating code fences and surrounding prose."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (text.find("["), text.find("{")) if i >= 0]
    if not starts:
        raise ValueError("no JSON found")
    start = min(starts)
    closer = "]" if text[start] == "[" else "}"
    end = text.rfind(closer)
    return json.loads(text[start : end + 1])


def _norm(x: Any) -> Any:
    if isinstance(x, float):
        return round(x, 2)
    if isinstance(x, dict):
        return {str(k): _norm(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_norm(v) for v in x]
    return x


def _atoms(x: Any) -> set[str]:
    """Elements used for partial credit: list items or dict key/value pairs."""
    if isinstance(x, list):
        return {json.dumps(v, sort_keys=True) for v in x}
    if isinstance(x, dict):
        return {json.dumps([k, v], sort_keys=True) for k, v in x.items()}
    return {json.dumps(x, sort_keys=True)}


def f1(pred: set[str], gold: set[str]) -> float:
    if not pred and not gold:
        return 1.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(gold)
    return 2 * p * r / (p + r)


def first_number(text: str) -> float | None:
    m = NUMBER_RE.search(text.replace(" ", ""))
    return float(m.group(0).replace(",", "")) if m else None


def score_answer(pred: str, gold: str, answer_type: str, facts: list[str] | None = None) -> dict:
    """Return {"valid": bool, "exact": bool, "f1": float} for one prediction."""
    if answer_type == "json":
        gold_obj = _norm(json.loads(gold))
        try:
            pred_obj = _norm(extract_json(pred))
        except (ValueError, json.JSONDecodeError):
            return {"valid": False, "exact": False, "f1": 0.0}
        exact = pred_obj == gold_obj
        return {
            "valid": True,
            "exact": exact,
            "f1": 1.0 if exact else f1(_atoms(pred_obj), _atoms(gold_obj)),
        }
    if answer_type == "label":

        def clean(t):
            return t.strip().strip("`\"'. ").upper()

        ok = (
            clean(pred) == clean(gold) or clean(gold) in re.findall(r"[A-Z_]{3,}", pred.upper())[:1]
        )
        return {"valid": bool(pred.strip()), "exact": ok, "f1": float(ok)}
    if answer_type in ("money", "number"):
        p, g = first_number(pred), first_number(gold)
        ok = p is not None and g is not None and abs(p - g) <= 0.01
        if ok and answer_type == "money":
            gold_cur = gold.split()[-1] if len(gold.split()) > 1 else ""
            ok = gold_cur in pred
        return {"valid": p is not None, "exact": ok, "f1": float(ok)}
    # free text: recall of required facts
    facts = facts or []
    hits = sum(1 for f in facts if f in pred)
    recall = hits / len(facts) if facts else float(pred.strip() == gold.strip())
    return {"valid": bool(pred.strip()), "exact": recall == 1.0, "f1": recall}


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """rows: dicts with task, category and the score_answer fields."""

    def summarize(group):
        n = len(group)
        return {
            "n": n,
            "valid": round(sum(r["valid"] for r in group) / n, 4),
            "exact": round(sum(r["exact"] for r in group) / n, 4),
            "f1": round(sum(r["f1"] for r in group) / n, 4),
        }

    by_task, by_cat = defaultdict(list), defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
        by_cat[r["category"]].append(r)
    return {
        "overall": summarize(rows) if rows else {},
        "by_category": {k: summarize(v) for k, v in sorted(by_cat.items())},
        "by_task": {k: summarize(v) for k, v in sorted(by_task.items())},
    }
