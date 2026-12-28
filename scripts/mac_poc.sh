#!/usr/bin/env bash
# Proof of concept on an Apple Silicon Mac: fine-tune a small model on the 1,000 labelled
# airline orders, measure it against the base model, and ask it questions about orders.
#
#   scripts/mac_poc.sh setup                 1. create .venv and install (once, ~3 GB)
#   scripts/mac_poc.sh data ORDERS.zip       2. unpack the orders and build the dataset
#   scripts/mac_poc.sh baseline              3. score the untrained base model
#   scripts/mac_poc.sh speedtest             4. 10 training steps -> estimated full training time
#   scripts/mac_poc.sh train                 5. full training (hours; rerun to resume)
#   scripts/mac_poc.sh eval                  6. score the fine-tuned model, compare with baseline
#   scripts/mac_poc.sh ask [ORDER.json]      7. ask your model questions about an order
#   scripts/mac_poc.sh compare                  (print the comparison again)
#   scripts/mac_poc.sh stop                     (from another window: stop a stuck step)
#
# Same steps with Apple MLX instead of PyTorch for training (often faster on a Mac);
# data and baseline are shared, scoring still uses PyTorch on the merged model:
#   scripts/mac_poc.sh mlx-setup             install MLX into .venv (once)
#   scripts/mac_poc.sh mlx-speedtest         3 training steps -> estimated full training time
#   scripts/mac_poc.sh mlx-train             full training (rerun to resume)
#   scripts/mac_poc.sh mlx-eval              merge, score, compare with baseline
#   scripts/mac_poc.sh mlx-ask [ORDER.json]  ask the MLX-trained model
#   scripts/mac_poc.sh serve                 run the MLX-trained model as a local API
#                                            (http://localhost:8090/v1, OpenAI-compatible) for
#                                            other apps, e.g. Order Experience Scoring
#
# Settings (environment variables, all optional):
#   CONFIG      training config            (configs/mac-poc-0.5b.yaml; larger: mac-poc-1.5b.yaml)
#   BASE_MODEL  base model for every step  (from CONFIG)
#   RAW_DIR     unpacked orders            (data/raw/order_histories_1000)
#   DATA_DIR    built dataset              (data/oneorder_mac)
#   OUT_DIR     adapter and results        (from CONFIG: outputs/mac-poc-0.5b)
#   MAX_CHARS   characters per training conversation (16000, ~5.5k tokens)
#   EVAL_LIMIT  questions in the all-task evaluation sample (150)
#   TRAIN_ARGS  extra config overrides, e.g. "training.num_train_epochs=1"
#   MLX_MODEL   MLX model to train instead of the base model, e.g. a 4-bit one:
#               mlx-community/Qwen2.5-1.5B-Instruct-4bit (with CONFIG=configs/mac-poc-1.5b.yaml)
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG=${CONFIG:-configs/mac-poc-0.5b.yaml}
RAW_DIR=${RAW_DIR:-data/raw/order_histories_1000}
DATA_DIR=${DATA_DIR:-data/oneorder_mac}
MAX_CHARS=${MAX_CHARS:-16000}
EVAL_LIMIT=${EVAL_LIMIT:-150}
TRAIN_ARGS=${TRAIN_ARGS:-}
if [[ -n "${BASE_MODEL:-}" ]]; then TRAIN_ARGS="model.name_or_path=$BASE_MODEL $TRAIN_ARGS"; fi
if [[ -n "${MLX_MODEL:-}" ]]; then TRAIN_ARGS="mlx.model=$MLX_MODEL $TRAIN_ARGS"; fi
CORE_TASKS="diag_outcome diag_summary oo_passengers oo_itinerary oo_tickets oo_payments
ver_state_at ver_status_history svc_segment_impact svc_lookup"

if [[ -f .venv/bin/activate && -z "${VIRTUAL_ENV:-}" ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_ENABLE_MPS_FALLBACK=1  # run any op the Mac GPU lacks on the CPU instead of failing
export TOKENIZERS_PARALLELISM=false

say() { printf '\n=== %s ===\n' "$*"; }
config_value() {  # config_value model.name_or_path
  python -c 'import sys, yaml
value = yaml.safe_load(open(sys.argv[1]))
for key in sys.argv[2].split("."):
    value = value[key]
print(value)' "$CONFIG" "$1"
}
# (before `setup` has installed Python packages this can fail; setup doesn't need OUT_DIR)
OUT_DIR=${OUT_DIR:-$(config_value training.output_dir 2>/dev/null || echo outputs/mac-poc)}
base_model() {
  if [[ -n "${BASE_MODEL:-}" ]]; then echo "$BASE_MODEL"; return; fi
  config_value model.name_or_path
}
keep_awake() {  # a sleeping Mac stops training: keep it awake until this script exits
  # caffeinate watches this script's process (-w), so it also covers shell functions.
  if command -v caffeinate >/dev/null 2>&1 && [[ -z "${CAFFEINATED:-}" ]]; then
    caffeinate -i -w $$ &
    CAFFEINATED=1
  fi
  "$@"
}
need_data() {
  [[ -f "$DATA_DIR/train.jsonl" ]] || { echo "No dataset in $DATA_DIR - run: $0 data ORDERS.zip"; exit 1; }
}
need_adapter() {
  [[ -d "$OUT_DIR/final" ]] || { echo "No trained adapter in $OUT_DIR/final - run: $0 train"; exit 1; }
}

cmd_setup() {
  say "Checking the machine"
  if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    echo "Warning: this is not an Apple Silicon Mac; training will not use a Mac GPU."
  fi
  python3 -c 'import sys; assert sys.version_info >= (3, 10), f"Python 3.10+ needed, found {sys.version.split()[0]}"'
  say "Creating .venv and installing (PyTorch, transformers, peft, datasets)"
  python3 -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  pip install --upgrade pip
  pip install -e ".[dev]"
  python -c 'import torch; print("torch", torch.__version__, "| Mac GPU (MPS) available:", torch.backends.mps.is_available())'
}

cmd_data() {
  local zip=${1:-}
  if [[ -n "$zip" ]]; then
    say "Unpacking $zip into $RAW_DIR"
    python - "$zip" "$RAW_DIR" <<'PY'
import sys, zipfile
from pathlib import Path
zip_path, dest = sys.argv[1], Path(sys.argv[2])
dest.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(zip_path) as z:
    for member in z.infolist():
        target = (dest / member.filename).resolve()
        if dest.resolve() not in target.parents and target != dest.resolve():
            sys.exit(f"Refusing to extract {member.filename!r}: path leaves {dest}")
    z.extractall(dest)
if not (dest / "orders").is_dir():  # zip with a single top-level folder
    inner = [p for p in dest.iterdir() if (p / "orders").is_dir()]
    if len(inner) == 1:
        for p in inner[0].iterdir():
            p.rename(dest / p.name)
n = len(list((dest / "orders").glob("*.json")))
print(f"{n} order files in {dest / 'orders'}")
PY
  fi
  [[ -d "$RAW_DIR/orders" ]] || { echo "No orders in $RAW_DIR/orders - pass the zip: $0 data ORDERS.zip"; exit 1; }
  # Keep the test questions identical once a baseline has been scored on them: a rebuild
  # uses new fake names, and before/after must be measured on exactly the same questions.
  local keep_test=""
  if [[ -f "$DATA_DIR/test.jsonl" && -f "$OUT_DIR/eval_baseline_diag/metrics.json" ]]; then
    keep_test=$(mktemp)
    cp "$DATA_DIR/test.jsonl" "$keep_test"
  fi
  say "Building the dataset in $DATA_DIR (10 core tasks, up to $MAX_CHARS characters per conversation)"
  # shellcheck disable=SC2086
  python -m finetune.airline.oneorder_build --input "$RAW_DIR" --out "$DATA_DIR" \
    --train-variants 1 --max-chars "$MAX_CHARS" --tasks $CORE_TASKS
  if [[ -n "$keep_test" ]]; then
    mv "$keep_test" "$DATA_DIR/test.jsonl"
    echo "Kept the existing test questions, so the baseline scores stay comparable."
  fi
}

# Scores a model on (1) the diagnosis question for every test order and (2) an evenly spread
# sample of EVAL_LIMIT questions across all tasks. $1 = output prefix, $2.. = extra flags.
score() {
  local prefix=$1; shift
  say "Diagnosis on all test orders"
  python -m finetune.airline.evaluate --base "$(base_model)" "$@" --data "$DATA_DIR/test.jsonl" \
    --tasks diag_outcome --batch-size 2 --max-new-tokens 128 --out "$OUT_DIR/${prefix}_diag"
  say "Sample of $EVAL_LIMIT questions across all tasks"
  python -m finetune.airline.evaluate --base "$(base_model)" "$@" --data "$DATA_DIR/test.jsonl" \
    --limit "$EVAL_LIMIT" --batch-size 2 --max-new-tokens 512 --out "$OUT_DIR/${prefix}_sample"
}

cmd_baseline() {
  need_data
  say "Scoring the untrained base model (the 'before' numbers)"
  keep_awake score eval_baseline
}

cmd_speedtest() {
  need_data
  say "Speed test: 10 training steps (no evaluation)"
  # shellcheck disable=SC2086
  keep_awake python -m finetune.train --config "$CONFIG" --set training.max_steps=10 \
    "training.output_dir=$OUT_DIR-speedtest" data.eval_file=null training.save_strategy=no \
    $TRAIN_ARGS
}

cmd_train() {
  need_data
  say "Training (resumes from the last checkpoint if a previous run was stopped)"
  # shellcheck disable=SC2086
  keep_awake python -m finetune.train --config "$CONFIG" --resume \
    --set "training.output_dir=$OUT_DIR" $TRAIN_ARGS
}

cmd_eval() {
  need_data
  need_adapter
  say "Scoring the fine-tuned model (the 'after' numbers)"
  keep_awake score eval_tuned --adapter "$OUT_DIR/final"
  compare
}

compare() {
  say "Base model vs fine-tuned"
  python - "$OUT_DIR" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
def load(name):
    p = out / name / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else {}
def cell(v):
    return f"{v:8.2f}" if isinstance(v, (int, float)) else "       -"
# columns: base model, PyTorch-trained ("tuned"), MLX-trained ("mlx"), when present
cols = [(n, p) for n, p in (("base", "eval_baseline"), ("tuned", "eval_tuned"), ("mlx", "eval_mlx"))
        if (out / f"{p}_diag" / "metrics.json").exists() or n == "base"]
diag = {n: load(f"{p}_diag").get("diagnosis", {}) for n, p in cols}
sample = {n: load(f"{p}_sample") for n, p in cols}
n_diag = next((d["n"] for d in diag.values() if d.get("n")), "?")
title = f"Diagnosis (n={n_diag})"
print(f"{title:26s}" + "".join(f"{n:>8s}" for n, _ in cols))
for key in ("outcome_accuracy", "category_accuracy", "scenario_id_accuracy"):
    print(f"  {key:24s}" + "".join(cell(diag[n].get(key)) for n, _ in cols))
tasks = sorted({t for m in sample.values() for t in m.get("by_task", {})})
if tasks:
    print(f"\n{'All-task sample (exact)':26s}" + "".join(f"{n:>8s}" for n, _ in cols)
          + "    (f1: " + " / ".join(n for n, _ in cols) + ")")
    for t in tasks:
        row = [sample[n].get("by_task", {}).get(t, {}) for n, _ in cols]
        print(f"  {t:24s}" + "".join(cell(r.get("exact")) for r in row)
              + "    (" + " / ".join(cell(r.get("f1")).strip() for r in row) + ")")
if not diag["base"]:
    print("\n(run 'baseline' to fill in the base column)")
last = cols[-1][1]
print(f"\nPredictions to read through: {out}/{last}_sample/predictions.jsonl")
PY
}

cmd_ask() {  # cmd_ask [MODEL ADAPTER] [ORDER.json]: PyTorch adapter by default
  local model adapter
  if [[ "${1:-}" == "$OUT_DIR/mlx_fused" ]]; then
    model=$1; adapter=""; shift 2
    [[ -d "$model" ]] || { echo "No merged MLX model in $model - run: $0 mlx-eval"; exit 1; }
  else
    need_adapter
    model=$(base_model); adapter="$OUT_DIR/final"
  fi
  local order=${1:-}
  if [[ -z "$order" ]]; then  # default: the first held-out test order
    order=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["test"][0])' "$DATA_DIR/split_orders.json")
    order="$RAW_DIR/orders/$order"
    echo "No order given; using held-out test order $order"
  fi
  python -m finetune.airline.ask --base "$model" ${adapter:+--adapter "$adapter"} --order "$order"
}

cmd_serve() {
  need_mlx
  local adapter="$OUT_DIR/mlx" port=${PORT:-8090} model
  [[ -f "$adapter/adapters.safetensors" ]] || { echo "No MLX adapter in $adapter - run: $0 mlx-train"; exit 1; }
  model=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["model"])' "$adapter/adapter_config.json")
  say "Serving $model + the adapter in $adapter"
  echo "API: http://localhost:$port/v1 (OpenAI-compatible; model id: default_model)."
  echo "In Order Experience Scoring: Settings > Provider > Fine-tuned airline model."
  echo "Leave this window open while you use it; Ctrl-C stops the server."
  keep_awake python -m mlx_lm server --model "$model" --adapter-path "$adapter" --port "$port"
}

cmd_mlx_setup() {
  if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    echo "MLX needs an Apple Silicon Mac."; exit 1
  fi
  [[ -n "${VIRTUAL_ENV:-}" ]] || { echo "Run '$0 setup' first."; exit 1; }
  say "Installing MLX into .venv"
  pip install -e ".[mlx]"
  python -c 'import mlx.core as mx; print("MLX", mx.__version__, "| device:", mx.default_device())'
}

need_mlx() {
  python -c 'import mlx_lm' 2>/dev/null || { echo "MLX is not installed - run: $0 mlx-setup"; exit 1; }
}

cmd_mlx_speedtest() {
  need_data; need_mlx
  say "MLX speed test: ${STEPS:-3} training steps (no evaluation)"
  # shellcheck disable=SC2086
  keep_awake python -m finetune.mlx_train --config "$CONFIG" --max-steps "${STEPS:-3}" --no-eval \
    --set "training.output_dir=$OUT_DIR-speedtest" $TRAIN_ARGS
}

cmd_mlx_train() {
  need_data; need_mlx
  say "MLX training (resumes from the last checkpoint if a previous run was stopped)"
  # shellcheck disable=SC2086
  keep_awake python -m finetune.mlx_train --config "$CONFIG" --resume \
    --set "training.output_dir=$OUT_DIR" $TRAIN_ARGS
}

cmd_mlx_eval() {
  need_data; need_mlx
  [[ -f "$OUT_DIR/mlx/adapters.safetensors" ]] || { echo "No MLX adapter in $OUT_DIR/mlx - run: $0 mlx-train"; exit 1; }
  say "Merging the MLX adapter into the base model ($OUT_DIR/mlx_fused)"
  rm -rf "$OUT_DIR/mlx_fused"
  # shellcheck disable=SC2086
  python -m finetune.mlx_train --config "$CONFIG" --fuse "$OUT_DIR/mlx_fused" \
    --set "training.output_dir=$OUT_DIR" $TRAIN_ARGS
  say "Scoring the MLX-trained model (the 'after' numbers)"
  BASE_MODEL="$OUT_DIR/mlx_fused" keep_awake score eval_mlx
  compare
}

cmd_stop() {
  local pattern="finetune\.(train|mlx_train|airline\.)"
  if ! pgrep -f "$pattern" >/dev/null; then echo "Nothing running."; return; fi
  pgrep -fl "$pattern"
  pkill -INT -f "$pattern" || true          # like Ctrl-C: lets training stop cleanly
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    pgrep -f "$pattern" >/dev/null || { echo "Stopped."; return; }
    sleep 3
  done
  echo "Still running after 30 s; forcing it to stop."
  pkill -KILL -f "$pattern" || true
  sleep 1
  pgrep -f "$pattern" >/dev/null && echo "Could not stop it - restart the Mac." || echo "Stopped."
}

case "${1:-}" in
  setup) cmd_setup ;;
  data) shift; cmd_data "$@" ;;
  baseline) cmd_baseline ;;
  speedtest) cmd_speedtest ;;
  train) cmd_train ;;
  eval) cmd_eval ;;
  compare) compare ;;
  stop) cmd_stop ;;
  mlx-setup) cmd_mlx_setup ;;
  mlx-speedtest) cmd_mlx_speedtest ;;
  mlx-train) cmd_mlx_train ;;
  mlx-eval) cmd_mlx_eval ;;
  mlx-ask) shift; cmd_ask "$OUT_DIR/mlx_fused" "" "$@" ;;
  serve) cmd_serve ;;
  ask) shift; cmd_ask "$@" ;;
  *) sed -n '2,36p' "$0"; exit 1 ;;
esac
