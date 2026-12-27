# FIneTune

LoRA / QLoRA fine-tuning of causal language models with Hugging Face
`transformers` and `peft`. Train an adapter from a JSONL dataset, evaluate its
perplexity, generate with it, or merge it into a standalone model.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # add ,quant for 4-bit QLoRA (CUDA only)
```

## Data format

JSONL, one record per line. Two formats are accepted and can be mixed:

```json
{"instruction": "Translate to French.", "input": "Good morning", "output": "Bonjour"}
{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]}
```

Chat records use the tokenizer's chat template and train on the final
assistant message. By default the loss covers only the response tokens
(`data.train_on_prompt: false`). See `data/sample.jsonl` for examples.

## Train

```bash
finetune-train --config configs/default.yaml
```

Override any config value without editing the file:

```bash
finetune-train --set model.name_or_path=Qwen/Qwen2.5-0.5B-Instruct training.num_train_epochs=1 data.train_file=data/my_data.jsonl
```

The adapter is written to `<training.output_dir>/final`.

## Evaluate

```bash
finetune-eval --base HuggingFaceTB/SmolLM2-135M-Instruct --adapter outputs/default/final --data data/sample.jsonl
```

Reports response-token loss and perplexity. Run it without `--adapter` to get
the base model's baseline.

## Generate

```bash
finetune-generate --base HuggingFaceTB/SmolLM2-135M-Instruct --adapter outputs/default/final --instruction "What is the capital of Japan?"
```

Add `--chat` if you trained on chat-format data.

## Merge the adapter

```bash
finetune-generate --base HuggingFaceTB/SmolLM2-135M-Instruct --adapter outputs/default/final --merge-to outputs/merged
```

## Layout

```
configs/default.yaml   training config (model, LoRA, data, TrainingArguments)
data/sample.jsonl      small example dataset
src/finetune/
  config.py            YAML loading + --set overrides
  data.py              record formatting, tokenization, label masking, collator
  model.py             model/tokenizer loading, 4-bit quantization, LoRA
  train.py             training entry point
  evaluate.py          loss/perplexity evaluation
  inference.py         generation and adapter merging
tests/                 unit tests (no model download needed)
```

## Tests

```bash
pytest
```
