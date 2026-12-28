"""Dataset formatting and tokenization.

Two record formats are supported in JSONL files:

* Alpaca-style: ``{"instruction": ..., "input": ..., "output": ...}``
* Chat-style:   ``{"messages": [{"role": ..., "content": ...}, ...]}``, optionally with
  ``"tools"``: the function definitions the request offers (a list, or that list as a JSON
  string). They are rendered by the chat template exactly as a server does for the same
  request, so the model learns with the prompt it will see.

Each record is split into a *prompt* and a *response*. When ``train_on_prompt`` is
false, prompt tokens get label ``-100`` so the loss only covers the response.
"""

from __future__ import annotations

import json
from typing import Any

IGNORE_INDEX = -100


def record_tools(record: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The record's tool definitions, or None. Stored as a JSON string, so datasets with and
    without tools can share one file (Arrow can't infer one type for arbitrary schemas)."""
    tools = record.get("tools")
    if isinstance(tools, str):
        tools = json.loads(tools) if tools.strip() else None
    return tools or None


def _template_kwargs(tools: list[dict[str, Any]] | None) -> dict[str, Any]:
    return {"tools": tools} if tools else {}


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
    tools = record_tools(record)

    if getattr(tokenizer, "chat_template", None):
        prompt = tokenizer.apply_chat_template(
            history, tokenize=False, add_generation_prompt=True, **_template_kwargs(tools)
        )
    else:
        if tools:
            raise ValueError("Records with tools need a tokenizer with a chat template")
        prompt = "".join(f"<|{m['role']}|>\n{m['content']}\n" for m in history)
        prompt += "<|assistant|>\n"
    return prompt, last["content"]


def split_record(record: dict[str, Any], tokenizer: Any) -> tuple[str, str]:
    if "messages" in record:
        return format_chat(record, tokenizer)
    if "instruction" in record and "output" in record:
        return format_alpaca(record)
    raise ValueError(f"Unrecognized record format with keys: {sorted(record)}")


def _render_chat(
    messages: list[dict[str, str]],
    tokenizer: Any,
    add_generation_prompt: bool,
    tools: list[dict[str, Any]] | None = None,
) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **_template_kwargs(tools),
        )
    if tools:
        raise ValueError("Records with tools need a tokenizer with a chat template")
    text = "".join(f"<|{m['role']}|>\n{m['content']}\n" for m in messages)
    return text + ("<|assistant|>\n" if add_generation_prompt else "")


def tokenize_conversation(
    record: dict[str, Any], tokenizer: Any, max_length: int, train_on_prompt: bool = False
) -> dict[str, list[int]]:
    """Tokenize a multi-turn chat and train on EVERY assistant turn.

    The text is built incrementally from the chat template: for each assistant message,
    the template's prompt up to that turn is context (masked unless ``train_on_prompt``)
    and the rest of the turn, including its end-of-turn token, is learned.
    """
    messages = record["messages"]
    tools = record_tools(record)
    input_ids: list[int] = []
    labels: list[int] = []
    done = ""
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prompt = _render_chat(messages[:i], tokenizer, add_generation_prompt=True, tools=tools)
        full = _render_chat(messages[: i + 1], tokenizer, add_generation_prompt=False, tools=tools)
        if not prompt.startswith(done) or not full.startswith(prompt):
            raise ValueError(
                "The chat template does not render conversations as growing prefixes; "
                "multi-turn training needs a template that does (e.g. ChatML, Llama 3)."
            )
        context = tokenizer(prompt[len(done) :], add_special_tokens=False)["input_ids"]
        answer = tokenizer(full[len(prompt) :], add_special_tokens=False)["input_ids"]
        if not getattr(tokenizer, "chat_template", None) and tokenizer.eos_token_id is not None:
            answer = answer + [tokenizer.eos_token_id]
        input_ids += context + answer
        labels += (list(context) if train_on_prompt else [IGNORE_INDEX] * len(context)) + answer
        done = full
    input_ids, labels = input_ids[:max_length], labels[:max_length]
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


def tokenize_record(
    record: dict[str, Any],
    tokenizer: Any,
    max_length: int,
    train_on_prompt: bool = False,
) -> dict[str, list[int]]:
    if "messages" in record and sum(m["role"] == "assistant" for m in record["messages"]) > 1:
        return tokenize_conversation(record, tokenizer, max_length, train_on_prompt)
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
                print(
                    f"[data] dropped {before - len(ds)}/{before} {name} examples longer than "
                    f"max_length={max_length}"
                )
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
