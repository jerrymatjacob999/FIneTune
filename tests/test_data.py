import json

import pytest

from finetune.data import IGNORE_INDEX, format_alpaca, split_record, tokenize_record


class CharTokenizer:
    """Minimal stand-in for a HF tokenizer: one token per character."""

    eos_token_id = 0
    bos_token_id = None
    chat_template = None

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


TOK = CharTokenizer()


def test_alpaca_prompt_includes_input_block_only_when_present():
    with_input, _ = format_alpaca({"instruction": "Do X", "input": "ctx", "output": "y"})
    without, _ = format_alpaca({"instruction": "Do X", "input": "", "output": "y"})
    assert "### Input:\nctx" in with_input
    assert "### Input" not in without
    assert with_input.endswith("### Response:\n")


def test_chat_split_on_last_assistant_turn():
    rec = {
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
    }
    prompt, response = split_record(rec, TOK)
    assert response == "hello"
    assert "hi" in prompt and prompt.endswith("<|assistant|>\n")


def test_chat_must_end_with_assistant():
    with pytest.raises(ValueError):
        split_record({"messages": [{"role": "user", "content": "hi"}]}, TOK)


def test_unknown_format_raises():
    with pytest.raises(ValueError):
        split_record({"text": "foo"}, TOK)


def test_prompt_tokens_are_masked():
    rec = {"instruction": "Q", "input": "", "output": "ab"}
    prompt, _ = format_alpaca(rec)
    out = tokenize_record(rec, TOK, max_length=10_000)
    n = len(prompt)
    assert out["labels"][:n] == [IGNORE_INDEX] * n
    assert out["labels"][n:] == [ord("a"), ord("b"), TOK.eos_token_id]
    assert len(out["input_ids"]) == len(out["labels"]) == len(out["attention_mask"])


def test_train_on_prompt_keeps_prompt_labels():
    rec = {"instruction": "Q", "input": "", "output": "ab"}
    out = tokenize_record(rec, TOK, max_length=10_000, train_on_prompt=True)
    assert IGNORE_INDEX not in out["labels"]
    assert out["labels"] == out["input_ids"]


def test_truncation():
    rec = {"instruction": "Q", "input": "", "output": "ab"}
    out = tokenize_record(rec, TOK, max_length=16)
    assert len(out["input_ids"]) == len(out["labels"]) == 16


def test_sample_data_is_valid():
    with open("data/sample.jsonl", encoding="utf-8") as f:
        for line in f:
            split_record(json.loads(line), TOK)
