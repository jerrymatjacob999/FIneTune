"""Scoring examples from the Order Experience Scoring app: tools in the prompt, and the mix."""

import json

import pytest

from finetune.airline.experience_data import build
from finetune.data import IGNORE_INDEX, record_tools, tokenize_record

TOOLS = [
    {"type": "function", "function": {"name": "submit_score", "parameters": {"type": "object"}}}
]


class TemplateTokenizer:
    """One token per character, with a chat template that renders tools (like Qwen's)."""

    eos_token_id = 0
    bos_token_id = None
    chat_template = "stand-in"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, tools=None):
        text = f"<tools>{json.dumps(tools)}</tools>" if tools else ""
        text += "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")


def scoring_record(tools=TOOLS):
    rec = {
        "messages": [
            {"role": "system", "content": "Score it."},
            {"role": "user", "content": "order"},
            {"role": "assistant", "content": '{"overallScore": 70}'},
        ]
    }
    if tools is not None:
        rec["tools"] = json.dumps(tools)
    return rec


def text(ids):
    return "".join(chr(i) for i in ids if i)


def test_tools_are_read_from_a_json_string_or_a_list():
    assert record_tools(scoring_record()) == TOOLS
    assert record_tools({"tools": TOOLS}) == TOOLS
    assert record_tools({"tools": ""}) is None and record_tools({}) is None


def test_tools_are_rendered_into_the_prompt_and_only_the_answer_is_learned():
    tok = TemplateTokenizer()
    out = tokenize_record(scoring_record(), tok, max_length=10**6)
    n = sum(1 for x in out["labels"] if x == IGNORE_INDEX)
    prompt = text(out["input_ids"][:n])
    assert prompt.startswith("<tools>") and "submit_score" in prompt
    # the prompt is what a server renders for the same request
    expected = tok.apply_chat_template(
        scoring_record()["messages"][:-1], tokenize=False, add_generation_prompt=True, tools=TOOLS
    )
    assert prompt == expected
    assert text(out["labels"][n:]) == '{"overallScore": 70}'


def test_records_without_tools_render_as_before():
    tok = TemplateTokenizer()
    out = tokenize_record(scoring_record(tools=None), tok, max_length=10**6)
    assert "<tools>" not in text(out["input_ids"])


def test_multi_turn_records_render_tools_too():
    rec = scoring_record()
    rec["messages"] += [
        {"role": "user", "content": "why?"},
        {"role": "assistant", "content": "Because."},
    ]
    out = tokenize_record(rec, TemplateTokenizer(), max_length=10**6)
    assert text(out["input_ids"]).startswith("<tools>")
    assert "Because." in text(x for x in out["labels"] if x != IGNORE_INDEX)


def test_tools_need_a_chat_template():
    class Plain(TemplateTokenizer):
        chat_template = None

    with pytest.raises(ValueError, match="chat template"):
        tokenize_record(scoring_record(), Plain(), max_length=10**6)


def test_mix_adds_a_share_of_earlier_examples_and_keeps_validation_pure(tmp_path):
    lines = lambda n, tag: "".join(json.dumps({"tag": tag, "i": i}) + "\n" for i in range(n))  # noqa: E731
    (tmp_path / "scoring_train.jsonl").write_text(lines(10, "score"))
    (tmp_path / "scoring_val.jsonl").write_text(lines(3, "score"))
    old = tmp_path / "old.jsonl"
    old.write_text(lines(20, "old"))
    stats = build(tmp_path, old, 0.2, seed=1)
    train = [json.loads(x) for x in (tmp_path / "train.jsonl").read_text().splitlines()]
    val = [json.loads(x) for x in (tmp_path / "val.jsonl").read_text().splitlines()]
    assert stats["mixed_in"] == 4 and len(train) == 14
    assert sum(r["tag"] == "old" for r in train) == 4
    assert all(r["tag"] == "score" for r in val) and len(val) == 3
    # the same seed gives the same file, so a rebuild doesn't change training
    first = (tmp_path / "train.jsonl").read_text()
    build(tmp_path, old, 0.2, seed=1)
    assert (tmp_path / "train.jsonl").read_text() == first
