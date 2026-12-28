# FIneTune

LoRA / QLoRA fine-tuning of causal language models with Hugging Face
`transformers` and `peft`. Train an adapter from a JSONL dataset, evaluate its
perplexity, generate with it, or merge it into a standalone model.

It includes a pipeline for an **airline retailing model** that understands
orders in detail (offers and orders, ONE Order / NDC concepts) and is trained from
your own order-history JSON. The short version is below; the full guide is
[docs/airline.md](docs/airline.md).

## Airline order model: quick start

```bash
# 1. See the structure of your data (field paths only, no values)
airline-profile data/raw/orders.json --out docs/my_order_profile.md

# 2. Map your JSON to the canonical order: copy and edit the example adapter
cp adapters/example_order_history_adapter.py adapters/my_oms.py

# 3. Build train/val/test examples (pseudonymized, split by order)
airline-build-data --input data/raw/orders.json --adapter adapters/my_oms.py:adapt --out data/airline

# 4. Train, then score on held-out orders
finetune-train --config configs/airline-7b-qlora.yaml
airline-eval --base Qwen/Qwen2.5-7B-Instruct --adapter outputs/airline-7b/final --data data/airline/test.jsonl
```

**ONE Order change-log data** (versions with `CREATE`/`MODIFY` deltas, labelled with a
servicing scenario, like `synthetic_order_histories_1000`) has its own builder that trains
diagnosis ("what went wrong in this order?") together with structure and history
understanding. See [docs/airline_oneorder.md](docs/airline_oneorder.md):

```bash
airline-build-oneorder --input data/raw/order_histories_1000 --out data/oneorder
finetune-train --config configs/airline-oneorder-7b-qlora.yaml
airline-eval --base Qwen/Qwen2.5-7B-Instruct --adapter outputs/oneorder-7b/final --data data/oneorder/test.jsonl --tasks diag_outcome
```

**On an Apple Silicon Mac (free proof of concept):** `scripts/mac_poc.sh` trains a 0.5B
model on the Mac GPU, compares it with the base model and lets you ask it about orders.
See [docs/mac_poc.md](docs/mac_poc.md):

```bash
scripts/mac_poc.sh setup
scripts/mac_poc.sh data ~/Downloads/synthetic_order_histories_1000.zip
scripts/mac_poc.sh baseline && scripts/mac_poc.sh speedtest
scripts/mac_poc.sh train && scripts/mac_poc.sh eval
scripts/mac_poc.sh ask
```

The same steps can train with Apple MLX instead of PyTorch (`mlx-setup`, `mlx-speedtest`,
`mlx-train`, `mlx-eval`, `mlx-ask`), which is often faster on a Mac. `scoring-data`,
`scoring-train`, `scoring-eval` and `scoring-serve` teach it the Order Experience Scoring
app's task and serve it to that app (see the guide).

To try the whole pipeline without real data, generate synthetic orders first
(`airline-synth --n 1000 --out data/synthetic/orders.jsonl`) and build with
`--input data/synthetic/orders.jsonl`.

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
configs/airline-*.yaml airline order model configs (1.5B LoRA, 7B QLoRA, ONE Order 7B)
configs/mac-poc-*.yaml ONE Order proof of concept on an Apple Silicon Mac (0.5B default, 1.5B)
scripts/mac_poc.sh     Mac proof of concept: setup, data, baseline, train, eval, ask
data/sample.jsonl      small example dataset
adapters/              adapters mapping your order JSON to the canonical model
examples/airline/      synthetic sample orders, training records, profile
examples/oneorder/     a rendered change-log order and a training conversation
docs/airline.md        airline pipeline guide and canonical schema reference
docs/airline_oneorder.md  guide for ONE Order change-log data with scenario labels
docs/mac_poc.md        guide for the Mac proof of concept
src/finetune/
  config.py            YAML loading + --set overrides
  data.py              record formatting, tokenization (incl. multi-turn), label masking
  device.py            accelerator selection (NVIDIA GPU, Apple Silicon GPU, CPU)
  model.py             model/tokenizer loading, 4-bit quantization, LoRA
  train.py             training entry point (answer-only logits, resume, speed estimate)
  mlx_train.py         the same LoRA training with Apple MLX, plus merging for evaluation
  evaluate.py          loss/perplexity evaluation
  inference.py         generation and adapter merging
  airline/
    schema.py          canonical order model, derived values, consistency checks
    adapters.py        raw JSON loading, adapter resolution, event grouping
    schema_profile.py  value-free structure profile of raw data
    anonymize.py       pseudonymization of personal data
    synthetic.py       synthetic order + history generator
    tasks.py           task generators (Q&A, history, servicing, extraction, validation)
    build.py           dataset builder
    scoring.py, evaluate.py   per-task evaluation (+ diagnosis accuracy)
    oneorder.py        change-log reconstruction, diffs, compact rendering
    oneorder_tasks.py  diagnosis / structure / history / servicing tasks
    oneorder_build.py  builder: labels, pseudonymization, stratified split,
                       multi-turn conversations, scenario-marker stripping
    experience_data.py scoring examples from Order Experience Scoring, mixed with Q&A
    ask.py             ask a model questions about one order file
tests/                 unit tests (no model download needed)
```

## Tests

```bash
pytest
```
