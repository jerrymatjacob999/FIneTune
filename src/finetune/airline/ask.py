"""Ask a (fine-tuned) model questions about one airline order.

    airline-ask --base Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/mac-poc-1.5b/final \
                --order data/raw/order_histories_1000/orders/SYN_ORD_30004_E1_Refund_past_c....json

The order file is a ONE Order change-log JSON (the format of the training data). It is
rendered exactly as in training, so the model sees the same layout it learned from.
Without --question you get an interactive session: questions build on the conversation,
like the multi-turn training conversations. Type 'exit' (or Ctrl-D) to stop.

Example questions:
    Did a servicing failure occur? Classify it. Return JSON with outcome, category,
    scenario_id and scenario.
    Write a short summary of this booking and what happened to it.
    List the tickets with passenger, status and coupon statuses. Return a JSON list.
    What exactly changed in version 3?
"""

from __future__ import annotations

import argparse
import json
import time

from .oneorder import render
from .oneorder_tasks import SYSTEM_PROMPT

DEFAULT_QUESTION = (
    "Review this order and its change history. Did a servicing failure occur? Classify it. "
    "Return JSON with outcome, category, scenario_id and scenario."
)


def build_messages(order_text: str, questions_and_answers: list[tuple[str, str]], question: str):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for i, (q, a) in enumerate(questions_and_answers):
        messages.append({"role": "user", "content": f"{order_text}\n\n{q}" if i == 0 else q})
        messages.append({"role": "assistant", "content": a})
    content = question if questions_and_answers else f"{order_text}\n\n{question}"
    messages.append({"role": "user", "content": content})
    return messages


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--base", required=True, help="Base model name or path")
    p.add_argument("--adapter", default=None, help="Trained LoRA adapter (omit for the base model)")
    p.add_argument("--order", required=True, help="Order JSON file (ONE Order change-log format)")
    p.add_argument("--question", action="append", default=None,
                   help="Question to ask (repeatable). Omit for an interactive session.")
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--show-order", action="store_true", help="Print the rendered order first")
    args = p.parse_args(argv)

    import torch

    from ..device import best_device, describe
    from ..model import load_for_inference, load_tokenizer

    with open(args.order, encoding="utf-8") as f:
        raw = json.load(f)
    order_text = render(raw)
    if args.show_order:
        print(order_text, "\n")

    print(f"[ask] device: {describe()} | loading model ...", flush=True)
    tok = load_tokenizer({"name_or_path": args.adapter or args.base})
    model = load_for_inference(args.base, args.adapter)
    device = best_device()
    model.to(device)

    def answer(messages) -> str:
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        started = time.time()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        print(f"[ask] {enc['input_ids'].shape[1]} prompt tokens, "
              f"{time.time() - started:.1f}s", flush=True)
        return text

    history: list[tuple[str, str]] = []
    questions = args.question
    if questions:
        for q in questions:
            a = answer(build_messages(order_text, history, q))
            print(f"\nQ: {q}\nA: {a}\n")
            history.append((q, a))
        return

    print(f"Order {raw.get('orderId')} loaded. Ask questions (empty line = diagnosis, "
          "'exit' to quit).")
    while True:
        try:
            q = input("\n> ").strip()
        except EOFError:
            break
        if q.lower() in ("exit", "quit"):
            break
        q = q or DEFAULT_QUESTION
        a = answer(build_messages(order_text, history, q))
        print(a)
        history.append((q, a))


if __name__ == "__main__":
    main()
