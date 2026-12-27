"""Evaluate a fine-tuned model on held-out airline tasks, per task and category.

    airline-eval --base Qwen/Qwen2.5-7B-Instruct --adapter outputs/airline/final \
                 --data data/airline/test.jsonl --out outputs/airline/eval

Or score an existing predictions file (JSONL with the test record fields plus "prediction"):

    airline-eval --predictions outputs/airline/eval/predictions.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .scoring import aggregate, extract_json, score_answer

DIAG_FIELDS = ("outcome", "category", "scenario_id")


def diagnosis_accuracy(records: list[dict]) -> dict:
    """Field-level accuracy for diag_outcome answers (outcome, category, scenario)."""
    diag = [r for r in records if r["task"] == "diag_outcome"]
    if not diag:
        return {}
    hits = dict.fromkeys(DIAG_FIELDS, 0)
    for rec in diag:
        gold = json.loads(rec["messages"][-1]["content"])
        try:
            pred = extract_json(rec["prediction"])
        except (ValueError, json.JSONDecodeError):
            pred = {}
        for field in DIAG_FIELDS:
            hits[field] += isinstance(pred, dict) and str(pred.get(field)) == str(gold.get(field))
    return {"n": len(diag), **{f"{k}_accuracy": round(v / len(diag), 4) for k, v in hits.items()}}


def score_records(records: list[dict]) -> tuple[list[dict], dict]:
    rows = []
    for rec in records:
        gold = rec["messages"][-1]["content"]
        s = score_answer(rec["prediction"], gold, rec["answer_type"], rec.get("facts"))
        rows.append({"task": rec["task"], "category": rec["category"], **s})
    metrics = aggregate(rows)
    if diag := diagnosis_accuracy(records):
        metrics["diagnosis"] = diag
    return rows, metrics


def generate_predictions(records, base, adapter, batch_size, max_new_tokens):
    import torch

    from ..device import best_device
    from ..model import load_for_inference, load_tokenizer

    tok = load_tokenizer({"name_or_path": adapter or base})
    tok.padding_side = "left"
    model = load_for_inference(base, adapter)
    device = best_device()
    model.to(device)
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        prompts = [
            tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True)
            for r in batch
        ]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id
            )
        for rec, seq in zip(batch, out, strict=True):
            rec["prediction"] = tok.decode(
                seq[enc["input_ids"].shape[1] :], skip_special_tokens=True
            )
        print(f"generated {min(i + batch_size, len(records))}/{len(records)}", flush=True)
    return records


def spread_sample(records: list, limit: int | None) -> list:
    """Evenly spaced subset, so a sample covers many orders and tasks, not the first few."""
    if limit is None or limit >= len(records):
        return records
    step = len(records) / limit
    return [records[int(i * step)] for i in range(limit)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--base", help="Base model name or path")
    p.add_argument("--adapter", default=None, help="Trained LoRA adapter (omit for baseline)")
    p.add_argument("--data", default="data/airline/test.jsonl")
    p.add_argument("--predictions", default=None, help="Score this predictions file instead")
    p.add_argument("--tasks", nargs="*", default=None,
                   help="Only evaluate these tasks, e.g. --tasks diag_outcome")
    p.add_argument("--limit", type=int, default=None,
                   help="Score an evenly spread sample of this many records")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--out", default="outputs/airline/eval")
    args = p.parse_args(argv)

    if args.predictions:
        with open(args.predictions, encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
    else:
        if not args.base:
            raise SystemExit("--base is required unless --predictions is given")
        with open(args.data, encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        if args.tasks:
            records = [r for r in records if r["task"] in set(args.tasks)]
        records = spread_sample(records, args.limit)
        records = generate_predictions(
            records, args.base, args.adapter, args.batch_size, args.max_new_tokens
        )

    _rows, metrics = score_records(records)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.predictions:
        with open(out / "predictions.jsonl", "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics["overall"], indent=2))
    for cat, m in metrics["by_category"].items():
        print(f"{cat:5s} exact={m['exact']:.3f} f1={m['f1']:.3f} valid={m['valid']:.3f} n={m['n']}")
    if "diagnosis" in metrics:
        print("diagnosis:", json.dumps(metrics["diagnosis"]))


if __name__ == "__main__":
    main()
