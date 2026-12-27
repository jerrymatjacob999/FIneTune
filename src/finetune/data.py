"""Dataset formatting and tokenization.

Two record formats are supported in JSONL files:

* Alpaca-style: ``{"instruction": ..., "input": ..., "output": ...}``
* Chat-style:   ``{"messages": [{"role": ..., "content": ...}, ...]}``

Each record is split into a *prompt* and a *response*. When ``train_on_prompt`` is
false, prompt tokens get label ``-100`` so the loss only covers the response.
"""

from __future__ import annotations

from typing import Any

IGNORE_INDEX = -100

PROMPT_TEMPLATE = (
    "Below is an instruction that describes a task{ctx}. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n{input_block}### Response:\n"
)


def format_alpaca(record: dict[str, Any]) -> tuple[str, str]:
    instruction = record["instruction"].strip()
    inp = (record.get("input") or "").strip()
    prompt = PROMPT_TEMPLATE.format(
        ctx=", paired with an input that provides further context" if inp else "",
        instruction=instruction,
        input_block=f"### Input:\n{inp}\n\n" if inp else "",
    )
    return prompt, record["output"].strip()


def format_chat(record: dict[str, Any], tokenizer: Any) -> tuple[str, str]:
    """Split a chat record into (prompt, response) around the final assistant turn."""
    messages = record["messages"]
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("Chat records must end with an assistant message")
    history, last = messages[:-1], messages[-1]

    if getattr(tokenizer, "chat_template", None):
        prompt = tokenizer.apply_chat_template(
            history, tokenize=False, add_generation_prompt=True
        )
    else:
        prompt = "".join(f"<|{m['role']}|>\n{m['content']}\n" for m in history)
        prompt += "<|assistant|>\n"
    return prompt, last["content"]


def split_record(record: dict[str, Any], tokenizer: Any) -> tuple[str, str]:
    if "messages" in record:
        return format_chat(record, tokenizer)
    if "instruction" in record and "output" in record:
        return format_alpaca(record)
    raise ValueError(f"Unrecognized record format with keys: {sorted(record)}")


def tokenize_record(
    record: dict[str, Any],
    tokenizer: Any,
    max_length: int,
    train_on_prompt: bool = False,
) -> dict[str, list[int]]:
    prompt, response = split_record(record, tokenizer)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    response_ids = tokenizer(response, add_special_tokens=False)["input_ids"]

    eos = tokenizer.eos_token_id
    if eos is not None:
        response_ids = response_ids + [eos]
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is not None and getattr(tokenizer, "add_bos_token", False):
        prompt_ids = [bos] + prompt_ids

    input_ids = (prompt_ids + response_ids)[:max_length]
    prompt_labels = list(prompt_ids) if train_on_prompt else [IGNORE_INDEX] * len(prompt_ids)
    labels = (prompt_labels + response_ids)[:max_length]
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


def load_datasets(data_cfg: dict[str, Any], tokenizer: Any, seed: int = 42):
    """Load and tokenize train/eval datasets as Hugging Face ``Dataset`` objects."""
    from datasets import load_dataset

    files = {"train": data_cfg["train_file"]}
    if data_cfg.get("eval_file"):
        files["eval"] = data_cfg["eval_file"]
    raw = load_dataset("json", data_files=files)

    train, evaluation = raw["train"], raw.get("eval")
    split = data_cfg.get("eval_split") or 0
    if evaluation is None and split > 0 and len(train) > 1:
        parts = train.train_test_split(test_size=split, seed=seed)
        train, evaluation = parts["train"], parts["test"]

    max_length = data_cfg.get("max_length", 512)
    # "drop" (default) skips examples longer than max_length; truncating would cut off the
    # response, which is the part the model learns from. "truncate" keeps the old behaviour.
    drop = data_cfg.get("overlength", "drop") == "drop"

    def _tok(rec):
        return tokenize_record(
            rec,
            tokenizer,
            max_length=10**9 if drop else max_length,
            train_on_prompt=data_cfg.get("train_on_prompt", False),
        )

    def _prepare(ds, name):
        ds = ds.map(_tok, remove_columns=ds.column_names, desc=f"Tokenizing {name}")
        if drop:
            before = len(ds)
            ds = ds.filter(lambda r: len(r["input_ids"]) <= max_length)
            if len(ds) < before:
                print(f"[data] dropped {before - len(ds)}/{before} {name} examples longer than "
                      f"max_length={max_length}")
        return ds

    train = _prepare(train, "train")
    if evaluation is not None:
        evaluation = _prepare(evaluation, "eval")
    return train, evaluation


class PaddingCollator:
    """Right-pads input_ids/attention_mask/labels to the longest sequence in the batch."""

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int | None = 8):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: list[dict[str, list[int]]]):
        import torch

        longest = max(len(f["input_ids"]) for f in features)
        m = self.pad_to_multiple_of
        if m:
            longest = ((longest + m - 1) // m) * m

        def pad(seq, value):
            return list(seq) + [value] * (longest - len(seq))

        return {
            "input_ids": torch.tensor([pad(f["input_ids"], self.pad_token_id) for f in features]),
            "attention_mask": torch.tensor([pad(f["attention_mask"], 0) for f in features]),
            "labels": torch.tensor([pad(f["labels"], IGNORE_INDEX) for f in features]),
        }
