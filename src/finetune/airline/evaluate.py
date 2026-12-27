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

from .scoring import aggregate, score_answer


def score_records(records: list[dict]) -> tuple[list[dict], dict]:
    rows = []
    for rec in records:
        gold = rec["messages"][-1]["content"]
        s = score_answer(rec["prediction"], gold, rec["answer_type"], rec.get("facts"))
        rows.append({"task": rec["task"], "category": rec["category"], **s})
    return rows, aggregate(rows)


def generate_predictions(records, base, adapter, batch_size, max_new_tokens):
    import torch

    from ..model import load_for_inference, load_tokenizer

    tok = load_tokenizer({"name_or_path": adapter or base})
    tok.padding_side = "left"
    model = load_for_inference(base, adapter)
    device = "cuda" if torch.cuda.is_available() else "cpu"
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


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--base", help="Base model name or path")
    p.add_argument("--adapter", default=None, help="Trained LoRA adapter (omit for baseline)")
    p.add_argument("--data", default="data/airline/test.jsonl")
    p.add_argument("--predictions", default=None, help="Score this predictions file instead")
    p.add_argument("--limit", type=int, default=None)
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
            records = [json.loads(line) for line in f if line.strip()][: args.limit]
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


if __name__ == "__main__":
    main()
