"""Compute loss and perplexity of a (fine-tuned) model on a JSONL dataset.

    finetune-eval --base HuggingFaceTB/SmolLM2-135M-Instruct \
                  --adapter outputs/default/final --data data/sample.jsonl
"""

from __future__ import annotations

import argparse
import json
import math


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--base", required=True, help="Base model name or path")
    p.add_argument("--adapter", default=None, help="Path to a trained LoRA adapter")
    p.add_argument("--data", required=True, help="JSONL file to evaluate on")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=4)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    import torch

    from .data import IGNORE_INDEX, PaddingCollator, tokenize_record
    from .device import best_device
    from .model import load_for_inference, load_tokenizer

    tokenizer = load_tokenizer({"name_or_path": args.adapter or args.base})
    model = load_for_inference(args.base, args.adapter)
    device = best_device()
    model.to(device)

    with open(args.data, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    features = [tokenize_record(r, tokenizer, args.max_length) for r in records]
    collate = PaddingCollator(tokenizer.pad_token_id)

    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(features), args.batch_size):
            batch = {k: v.to(device) for k, v in collate(features[i : i + args.batch_size]).items()}
            logits = model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
            ).logits
            shift_logits = logits[:, :-1].reshape(-1, logits.size(-1))
            shift_labels = batch["labels"][:, 1:].reshape(-1)
            loss = torch.nn.functional.cross_entropy(
                shift_logits.float(), shift_labels, ignore_index=IGNORE_INDEX, reduction="sum"
            )
            total_loss += loss.item()
            total_tokens += (shift_labels != IGNORE_INDEX).sum().item()

    mean_loss = total_loss / max(total_tokens, 1)
    result = {"loss": mean_loss, "perplexity": math.exp(mean_loss), "tokens": total_tokens}
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
