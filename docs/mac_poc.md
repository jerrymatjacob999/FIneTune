# Proof of concept on an Apple Silicon Mac

This trains a small airline order model on your own Mac, for free, from the 1,000 labelled
ONE Order histories. You go through every step of a real fine-tuning project: build the
data, measure the base model, fine-tune it, measure it again, then ask it questions about
orders.

It is set up for an **Apple Silicon Mac with 24 GB of memory** (M1 or later). Everything
below has been run end to end on Linux with a tiny test model. It has not been run on a Mac,
so the memory use and speed on your machine are estimates until your speed test measures them.

## What gets trained

| | Mac proof of concept | Full model (cloud GPU) |
|---|---|---|
| Base model | Qwen2.5-0.5B-Instruct (1.5B optional) | Qwen2.5-7B-Instruct |
| Weights | bf16 on the Mac GPU | 4-bit (needs an NVIDIA GPU) |
| Tasks | 10 core tasks | all 15 |
| Conversations | ≤16k characters, max 6,144 tokens | 2 per order, ≤36k characters |
| Training tokens | ~6.8M, 1 epoch | ~10M per epoch, 3 epochs |
| Config | `configs/mac-poc-0.5b.yaml` (default) | `configs/airline-oneorder-7b-qlora.yaml` |

**Why 0.5B by default:** on a 24 GB M5 the 1.5B model took about 3 minutes per training step
at first, then slowed to 27 minutes as memory built up, an estimated 62 hours for 2 epochs.
The 0.5B model needs about a third of the work per step, and the configs now free cached GPU
memory after every step. The 1.5B model is still available:
`CONFIG=configs/mac-poc-1.5b.yaml` in front of each command (results go to
`outputs/mac-poc-1.5b`).

The 10 core tasks are the diagnosis (`diag_outcome`, `diag_summary`), structure questions
(passengers, itinerary, tickets, payments), history questions (status at a version, status
history) and servicing questions (segment impact, service lookup). The longest-answer tasks
(full order item, per-passenger services, fare rules, version log, version diffs) are left
out to keep conversations within the Mac's memory. Add them back with `--tasks` if your
speed test leaves room.

Each training conversation holds one order followed by its questions and answers; when they
don't fit in 16,000 characters, the order gets a second conversation for the remaining
questions. 141 orders are too long for the budget on their own; they are trained on the
diagnosis question only, so a large order isn't repeated once per question. About 12% of
the training orders (the longest, over ~6,000 tokens) don't fit the 6,144-token limit and
are skipped; training prints how many.

**Why 6,144 tokens:** the first measurement on a 24 GB M5, at 8,192 tokens, used 6 GB of
swap and took 10 minutes per training step. Below 6,144, many more orders are lost: at
4,096, more than half.

**What to expect:** the small model should learn the order structure and history questions
well. The diagnosis (which of the 56 scenarios happened) is harder, and a small model will
score lower there than 7B would. Comparing before and after per task is what this proof
of concept is for.

## Memory: why this fits in 24 GB

macOS lets the GPU use only part of the unified memory; on a 24 GB Mac it's roughly 16 GB.
Estimated use at a 6k-token conversation (not yet profiled on a Mac; 8k tokens did not fit):

- model weights in bf16: about 3 GB;
- LoRA adapter and its optimizer state: well under 1 GB;
- activations, with gradient checkpointing: a few GB.

The largest cost would normally be the vocabulary scores: Qwen scores all 152k vocabulary
entries at every position, about 3.5 GB in fp32 for a 6k-token conversation. Training here
only computes them where the loss uses them, the answer tokens, which gives the identical
loss and gradients (checked in testing) at a fraction of the memory.

## Steps

All commands run from the repository folder in Terminal. Each step prints what it does.
Steps that take long keep the Mac awake (`caffeinate`); keep it plugged in.

```bash
scripts/mac_poc.sh setup
```

Creates `.venv` and installs PyTorch, transformers, peft and datasets (about 3 GB). Check
that the last line says `Mac GPU (MPS) available: True`. Python 3.10 or newer is needed:
if `python3 --version` shows an older one, install a newer Python first, for example from
python.org.

```bash
scripts/mac_poc.sh data ~/Downloads/synthetic_order_histories_1000.zip
```

Unpacks the zip into `data/raw/order_histories_1000` and builds the dataset in
`data/oneorder_mac`. Names and other personal details are replaced with pseudonyms. Orders
are split 806 / 97 / 97 for train / validation / test, with every scenario in each split.
Both folders are git-ignored, so the order data is never committed.

```bash
scripts/mac_poc.sh baseline
```

Scores the untrained base model: the diagnosis question on all 97 test orders, plus 150
questions spread across all tasks and test orders. These are the "before" numbers. The
first run downloads the model (about 3 GB) from Hugging Face. Rough estimate: under an hour.

```bash
scripts/mac_poc.sh speedtest
```

Runs 10 training steps and prints the measured time per step and an **estimate for the full
training run**. If it runs out of memory, see Troubleshooting.

```bash
scripts/mac_poc.sh train
```

The full training: 1 epoch, about 170 steps, with evaluation and a checkpoint halfway and
at the end. It takes hours; overnight is a good fit. If it stops (you close the lid, press
Ctrl-C, or the Mac restarts), run the same command again: it continues from the last
checkpoint. The adapter ends up in `outputs/mac-poc-0.5b/final` (about 35 MB).

```bash
scripts/mac_poc.sh eval
```

Scores the fine-tuned model on the same questions as the baseline and prints a comparison:

```
Diagnosis (n=97)              base   tuned
  outcome_accuracy            ...     ...
  category_accuracy           ...     ...
  scenario_id_accuracy        ...     ...

All-task sample (exact)       base   tuned    (f1 base / tuned)
  diag_outcome                ...     ...
  oo_passengers               ...     ...
  ...
```

`exact` is the share of answers that match exactly; `f1` gives partial credit for
partly right lists and JSON. The answers themselves are in
`outputs/mac-poc-0.5b/eval_tuned_sample/predictions.jsonl`, and reading a few is the best
way to see what the model learned. `scripts/mac_poc.sh compare` prints the table again.

```bash
scripts/mac_poc.sh ask
scripts/mac_poc.sh ask data/raw/order_histories_1000/orders/SOME_ORDER.json
```

Ask your model questions about an order. Without a file it picks one of the held-out test
orders, which the model never saw in training. Press Enter on an empty line for the
diagnosis question; type `exit` to stop. Follow-up questions build on the conversation,
the way the training conversations do. Questions phrased like the training ones work
best, for example:

- `List the passengers. Return a JSON list.`
- `List the tickets with passenger, status and coupon statuses. Return a JSON list.`
- `Write a short summary of this booking and what happened to it.`
- `What was the order status after version 2?`

For scripting there is also the command behind it:

```bash
airline-ask --base Qwen/Qwen2.5-0.5B-Instruct --adapter outputs/mac-poc-0.5b/final \
    --order ORDER.json --question "List the passengers. Return a JSON list."
```

## Training with Apple MLX instead of PyTorch

MLX is Apple's machine-learning framework for Apple Silicon. It is often faster and uses
memory more efficiently than PyTorch on a Mac. The MLX commands train the same LoRA adapter
from the same config and data, with the same loss: every answer in a conversation, scored
only at the answer positions (checked to match the PyTorch loss exactly). The data and the
baseline are shared, so run `data` and `baseline` first as above. Then:

```bash
scripts/mac_poc.sh mlx-setup        # once: installs MLX into .venv
scripts/mac_poc.sh mlx-speedtest    # 3 steps -> estimated full training time
scripts/mac_poc.sh mlx-train        # full training; rerun the same command to resume
scripts/mac_poc.sh mlx-eval         # merge, score, compare with the baseline
scripts/mac_poc.sh mlx-ask          # ask the MLX-trained model about an order
```

- Training output goes to `outputs/mac-poc-0.5b/mlx`. `mlx-eval` merges the adapter into the
  base model (`outputs/mac-poc-0.5b/mlx_fused`, Hugging Face format) and scores that with
  the same evaluation as the baseline. The comparison table gets an `mlx` column.
- Each logged step shows the loss, seconds per step and peak memory. Validation runs halfway
  and at the end; the adapter kept is the one with the best validation loss.
- **4-bit (QLoRA on a Mac):** MLX can train on a 4-bit model, which makes the 1.5B model much
  lighter on memory:

  ```bash
  export CONFIG=configs/mac-poc-1.5b.yaml MLX_MODEL=mlx-community/Qwen2.5-1.5B-Instruct-4bit
  scripts/mac_poc.sh baseline        # the 1.5B baseline, if you haven't run it
  scripts/mac_poc.sh mlx-speedtest
  ```

  `mlx-eval` saves the merged model at full precision, so the scoring tools can read it.
- Run directly: `python -m finetune.mlx_train --config configs/mac-poc-0.5b.yaml`
  (`--max-steps N`, `--resume`, `--fuse DIR`). The adapter also works with mlx-lm's own
  tools, for example `mlx_lm.generate --model Qwen/Qwen2.5-0.5B-Instruct --adapter-path
  outputs/mac-poc-0.5b/mlx`.

The MLX code was tested with MLX's Linux (CPU) edition: training, resume, 4-bit training,
merging and scoring. It has not yet run on a Mac GPU, so the first `mlx-speedtest` on your
Mac is the first real speed measurement.

## Use the model in other apps (Order Experience Scoring)

`scripts/mac_poc.sh serve` runs the MLX-trained model as a local, OpenAI-compatible API at
`http://localhost:8090/v1` (model id `default_model`). Leave the window open while it's in
use; Ctrl-C stops it. `PORT=9000 scripts/mac_poc.sh serve` uses another port.

[Order Experience Scoring](https://github.com/jerrymatjacob999/My-Projects/tree/main/order-experience-scoring)
lists it as a provider: **Settings → Provider → Fine-tuned airline model (local, from
FIneTune)**, or `node cli/score.mjs --provider finetuned order.json`. That app asks for a
different task from the one trained here: a strict JSON experience score with an impact and
evidence for every event. Until the model is trained on scoring examples (next section),
expect it to often fail to return a valid score.

## Teach the model to score order experiences

The `scoring-*` commands train the 0.5B model (with MLX) for the scoring app's task, using
`configs/mac-poc-0.5b-scoring.yaml`. You need [Node.js](https://nodejs.org) (`brew install node`)
and the scoring app's folder next to this one, on the branch with the fine-tuned model
support:

```bash
git clone -b claude/finetuned-airline-model https://github.com/jerrymatjacob999/My-Projects.git ../My-Projects
```

(Elsewhere: set `SCORING_APP` to its `order-experience-scoring` folder.) Then, after `data`:

```bash
scripts/mac_poc.sh scoring-data        # ~1 minute
scripts/mac_poc.sh scoring-speedtest   # 3 steps -> estimated training time
scripts/mac_poc.sh scoring-train       # full training; rerun to resume
scripts/mac_poc.sh scoring-eval        # score the held-out test orders, with a report
scripts/mac_poc.sh scoring-serve       # use it in the app (Settings -> Fine-tuned airline model)
```

**What it learns from.** `scoring-data` runs the app's own export
(`eval/export-training.mjs`). For each training order it records the exact request the app
sends: the system prompt, the scoring message with names replaced by placeholders, and the
tool definition. It pairs each request with the answer to learn. The answers come from the app's rule-based
scale: every event at its reference impact, a rationale built from the facts, the evidence
paths, the overall score and a summary. The model learns the answer format and to follow the
reference. It will not judge better than the rules (yet). The validation and test orders are
the same as in `data`. 20% of the order-question examples are mixed in so the model keeps
them. That makes ~806 scoring + ~207 order-question examples, ~126 training steps.

**Checking it.** `scoring-eval` starts the model server, has the app score the 97 held-out
test orders through it, scores the same orders with the app's rule-based scorer, and writes
`outputs/mac-poc-0.5b-scoring/scoring_eval/report/report.html`. Read:

- **Operational reliability**: the share of orders that got no valid score (aim: under 5%).
- **Accuracy**: does the score fall below 70 for failed orders and stay at or above 70 for
  controls? The rule-based scorer gets 91.8% on these test orders; aim for the same.
- **Score drift**: average points between the model and the rule-based scorer (aim: under 5).
- **Grounding**: cited evidence that really exists on the order (aim: 100%).

### Stage 2: Claude writes the answers (paid, ~$2)

Trained on the rules' answers, the model scores exactly like the rule-based scorer, so it
inherits its blind spots. With `TEACHER=claude`, Claude scores the 903 training and
validation orders through the app's own engine. The model then learns from Claude's answers,
including its judgment where the facts call for moving away from the reference impact. The
test orders are never sent to Claude.

You need an Anthropic API key (https://console.anthropic.com, API keys). The app reads it
from `ANTHROPIC_API_KEY`. Then, in one Terminal window:

```bash
export TEACHER=claude                      # every scoring-* command below uses Claude's data
export ANTHROPIC_API_KEY=...               # stays in this window only
scripts/mac_poc.sh scoring-data            # shows the cost estimate and asks before paying
scripts/mac_poc.sh scoring-speedtest
scripts/mac_poc.sh scoring-train
scripts/mac_poc.sh scoring-eval
scripts/mac_poc.sh scoring-serve
```

- **Cost.** With Claude Haiku 5.5 at effort `high`, the estimate is ~$2.16 for 903 orders
  ($0.10 / $0.50 per million input / output tokens). Spending stops at `BUDGET_USD` (default
  `5`). Other models: `TEACHER_MODEL=claude-sonnet-5-6` (~$30 at `TEACHER_EFFORT=medium`) or
  `claude-opus-5-6` (~$59; needs 30-day data retention on your Anthropic account).
- **Interruptions.** Each answer is saved in `data/scoring_claude_mac/teacher_answers.jsonl`.
  A rerun pays only for orders still without one.
- **Quality check before training.** `scoring-data` prints how many answers score below 70
  for failed and for control orders. Most failed orders should be below 70 and most controls
  at 70 or above.
- **Separate folders.** The data goes to `data/scoring_claude_mac` and the model to
  `outputs/mac-poc-0.5b-scoring-claude`, so the rules-trained model stays. Leave out
  `TEACHER` (or open a new window) to use the rules-trained one again.
- **What's sent.** Each training order goes to Anthropic's API with names, e-mail addresses,
  order and ticket numbers replaced by placeholders, as when the app scores with Claude.

In practice stage 2 changed little: the app's prompt tells the model to use the rule-based
reference impact for each event and move at most 3 points from it, so Claude's answers stayed
close to the rules'.

### Stage 3: learned from outcomes, no rule-based scores (paid, ~$2)

Here the model learns the scoring from what is known about each training order: whether it
went wrong for the customer (FAILURE) or was handled well (CONTROL), the kind of problem, and
the score range that outcome calls for (the scenario's tier in the app's
`eval/config/expectations.json`, e.g. moderate failure 45-69, handled well 70-90).

- **No rule-based scores anywhere.** Neither the training answers nor the prompt contain the
  app's rule-based scores. The model's prompt says to judge each event from its facts.
- **Claude writes the explanations.** Claude Haiku 5.5 scores each training order with the
  same no-reference prompt, plus a note with the order's known outcome. The note goes only to
  Claude, never into the training data. If Claude's points miss the range, they are scaled
  into it, keeping which events matter most (`scoring-data` prints how many). Answers more
  than 3 times off are left out.
- **What stays in code:** reading the order into events (the extractor), and the checks that
  every cited fact exists in the order and that the score adds up. The rule-based scorer is
  only used as a yardstick in `scoring-eval`.

```bash
export TEACHER=outcome                     # every scoring-* command below uses this mode
export ANTHROPIC_API_KEY=...               # stays in this window only
scripts/mac_poc.sh scoring-data            # shows the cost estimate and asks before paying
scripts/mac_poc.sh scoring-train
scripts/mac_poc.sh scoring-eval
scripts/mac_poc.sh scoring-serve
```

In the app, pick **Fine-tuned airline model, learned from outcomes**: that sends the prompt
this model was trained on, without reference scores. The data goes to
`data/scoring_outcome_mac` and the model to `outputs/mac-poc-0.5b-scoring-outcome`.

The outcomes here come from a synthetic dataset, so the model learns its patterns. For real
orders, the same approach needs real outcomes as labels, such as complaints, refund claims,
survey scores or agents' reviews.

## Settings

The script takes optional environment variables, for example:

```bash
TRAIN_ARGS="training.num_train_epochs=1" scripts/mac_poc.sh train   # shorter run
EVAL_LIMIT=50 scripts/mac_poc.sh eval                               # quicker scoring
```

| Variable | Default | Meaning |
|---|---|---|
| `CONFIG` | `configs/mac-poc-0.5b.yaml` | training config (`configs/mac-poc-1.5b.yaml` for the larger model) |
| `BASE_MODEL` | from the config | base model for every step |
| `MAX_CHARS` | `16000` | character budget per training conversation (used by `data`) |
| `EVAL_LIMIT` | `150` | questions in the all-task sample |
| `TRAIN_ARGS` | | extra config overrides, `key=value` separated by spaces |
| `MLX_MODEL` | the base model | MLX model to train with the `mlx-*` commands, e.g. a 4-bit one |
| `STEPS` | `3` | steps in `mlx-speedtest` |
| `PORT` | `8090` | port for `serve`, `scoring-serve` and `scoring-eval` |
| `SCORING_APP` | `../My-Projects/order-experience-scoring` | the scoring app (for `scoring-data`, `scoring-eval`) |
| `SCORING_DIR` | `data/scoring_mac` (`data/scoring_<teacher>_mac` with `TEACHER=claude` or `outcome`) | scoring dataset |
| `TEACHER` | `rules` | who writes the scoring answers: `rules`, `claude` or `outcome` (learned from outcomes) |
| `TEACHER_MODEL`, `TEACHER_EFFORT` | `claude-haiku-5-5`, `high` | Claude model and effort for `TEACHER=claude` |
| `BUDGET_USD` | `5` | stop paying for Claude answers past this |
| `TEACHER_BASE_URL` | Anthropic's API | a company gateway for the Anthropic API |
| `RAW_DIR`, `DATA_DIR`, `OUT_DIR` | `data/raw/...`, `data/oneorder_mac`, from the config | folders |

## Troubleshooting

**The model server stops with `MPI found but it does not appear to be Open MPI`** and
`Abort trap: 6`: at start-up MLX probes for a library for multi-machine work (MPI), finds
the one Anaconda installed (MPICH), which it doesn't support, and aborts. `serve`,
`scoring-serve` and `scoring-eval` start the server through `finetune.mlx_serve`, which keeps
it to this one machine without that probe. `git pull` to get it.

**Out of memory, or very slow** (`MPS backend out of memory`, or Activity Monitor's Memory tab
shows red memory pressure or several GB of swap during the speed test): close other large
apps (browsers with many tabs, Docker) and test again. If it still swaps with the 0.5B
model, make conversations shorter (this skips more of the longest orders):
`TRAIN_ARGS="data.max_length=5120" scripts/mac_poc.sh speedtest`.

**Ctrl-C doesn't stop a step:** while the Mac is swapping, Python can take minutes to notice.
Open a second Terminal window, `cd ~/FIneTune`, and run `scripts/mac_poc.sh stop`.

**Training is much slower than the speed test estimate:** check that the Mac isn't
throttling on battery, and that the training output starts with `device: mps`. If it says
`cpu`, PyTorch can't see the Mac GPU: rerun `scripts/mac_poc.sh setup` and check its last line.

**`NotImplementedError` for an MPS operation:** the script already lets PyTorch run
unsupported operations on the CPU (`PYTORCH_ENABLE_MPS_FALLBACK=1`). If you run the Python
commands directly, set that variable yourself.

**The base model can't be downloaded:** the first run fetches it from huggingface.co.
Check your network connection; no account is needed for the Qwen2.5 models.

## Optional: use the model in Ollama or LM Studio

`airline-ask` is the simplest way to use the model, because it renders the order exactly as
in training. To load it in Ollama or LM Studio instead, merge the adapter into the base model
and convert it to GGUF with [llama.cpp](https://github.com/ggml-org/llama.cpp) (not tested
here):

```bash
finetune-generate --base Qwen/Qwen2.5-0.5B-Instruct --adapter outputs/mac-poc-0.5b/final \
    --merge-to outputs/mac-poc-0.5b/merged
python llama.cpp/convert_hf_to_gguf.py outputs/mac-poc-0.5b/merged \
    --outfile outputs/mac-poc-0.5b/airline-0.5b.gguf --outtype q8_0
```

Those apps send raw text to the model, so you have to paste in the order as rendered for
training (`airline-ask --show-order` prints it) and use the system prompt from
`src/finetune/airline/oneorder_tasks.py`.

## Moving to the full 7B model later

The same data pipeline and code train the 7B model on a cloud GPU. Only the config and data
settings change; see [airline_oneorder.md](airline_oneorder.md).
