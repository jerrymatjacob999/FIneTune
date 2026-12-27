"""Generate text with a base model plus an optional LoRA adapter.

    finetune-generate --base HuggingFaceTB/SmolLM2-135M-Instruct \
                      --adapter outputs/default/final \
                      --instruction "What is the capital of Japan?"

Use --merge-to DIR to write a standalone merged model instead of generating.
"""

from __future__ import annotations

import argparse


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", default=None)
    p.add_argument("--instruction", default=None)
    p.add_argument("--input", default="")
    p.add_argument("--chat", action="store_true",
                   help="Treat --instruction as a user chat message (uses the chat template)")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--merge-to", default=None, help="Merge adapter into base and save here")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    import torch

    from .data import format_alpaca, format_chat
    from .device import best_device
    from .model import load_for_inference, load_tokenizer

    tokenizer = load_tokenizer({"name_or_path": args.adapter or args.base})

    if args.merge_to:
        if not args.adapter:
            raise SystemExit("--merge-to requires --adapter")
        model = load_for_inference(args.base, args.adapter, merge=True)
        model.save_pretrained(args.merge_to)
        tokenizer.save_pretrained(args.merge_to)
        print(f"Merged model saved to {args.merge_to}")
        return

    if not args.instruction:
        raise SystemExit("--instruction is required unless --merge-to is given")

    if args.chat:
        record = {"messages": [{"role": "user", "content": args.instruction},
                               {"role": "assistant", "content": ""}]}
        prompt, _ = format_chat(record, tokenizer)
    else:
        prompt, _ = format_alpaca({"instruction": args.instruction, "input": args.input,
                                   "output": ""})

    model = load_for_inference(args.base, args.adapter)
    device = best_device()
    model.to(device)

    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.temperature > 0,
            temperature=args.temperature,
            top_p=args.top_p,
            pad_token_id=tokenizer.pad_token_id,
        )
    text = tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(text.strip())


if __name__ == "__main__":
    main()
