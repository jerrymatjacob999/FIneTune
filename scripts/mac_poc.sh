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
# Teach the model to score order experiences for Order Experience Scoring (MLX; needs Node.js
# and that app's folder, SCORING_APP). The scoring-* commands use configs/mac-poc-0.5b-scoring.yaml:
#   scripts/mac_poc.sh scoring-data          build scoring examples (after `data`)
#   scripts/mac_poc.sh scoring-speedtest     3 training steps -> estimated full training time
#   scripts/mac_poc.sh scoring-train         full training (rerun to resume)
#   scripts/mac_poc.sh scoring-eval          score the held-out test orders in the app, compare
#                                            with the app's rule-based scorer
#   scripts/mac_poc.sh scoring-serve         serve the scoring model for the app
# The answers it learns come from the app's rule-based scorer (free). With TEACHER=claude Claude
# writes them instead (paid, ~$2 with Claude Haiku 5.5; needs ANTHROPIC_API_KEY); it then uses
# its own folders, so the rules-trained model stays. Set it for every scoring-* command:
#   export TEACHER=claude
# With TEACHER=outcome the model learns to score from each training order's known outcome
# instead (bad experience or handled well, and the score range that calls for); no rule-based
# scores go into its training or its prompt. Claude Haiku 5.5 writes the explanations (paid,
# ~$2; needs ANTHROPIC_API_KEY). In the app, pick "Fine-tuned airline model, learned from outcomes".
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
#   SCORING_APP the Order Experience Scoring folder (../My-Projects/order-experience-scoring)
#   SCORING_DIR scoring dataset            (data/scoring_mac)
#   PORT        port for serve and scoring-eval (8090)
#   TEACHER     rules, claude or outcome     (rules)
#   TEACHER_MODEL, TEACHER_EFFORT  Claude model and effort (claude-haiku-5-5, high)
#   BUDGET_USD  stop paying for Claude answers past this (5)
#   TEACHER_BASE_URL  Anthropic API address, for a company gateway (https://api.anthropic.com)
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-}" in scoring-*) CONFIG=${CONFIG:-configs/mac-poc-0.5b-scoring.yaml} ;; esac
CONFIG=${CONFIG:-configs/mac-poc-0.5b.yaml}
SCORING_APP=${SCORING_APP:-../My-Projects/order-experience-scoring}
TEACHER=${TEACHER:-rules}
case "$TEACHER" in
  rules) SCORING_DIR=${SCORING_DIR:-data/scoring_mac} ;;
  claude) SCORING_DIR=${SCORING_DIR:-data/scoring_claude_mac} ;;
  outcome) SCORING_DIR=${SCORING_DIR:-data/scoring_outcome_mac} ;;
  *) echo "TEACHER must be rules, claude or outcome (got '$TEACHER')"; exit 1 ;;
esac
TEACHER_MODEL=${TEACHER_MODEL:-claude-haiku-5-5}
TEACHER_EFFORT=${TEACHER_EFFORT:-high}
BUDGET_USD=${BUDGET_USD:-5}
PORT=${PORT:-8090}
case "${1:-}" in
  scoring-*) TRAIN_ARGS="data.train_file=$SCORING_DIR/train.jsonl data.eval_file=$SCORING_DIR/val.jsonl ${TRAIN_ARGS:-}" ;;
esac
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
OUT_DIR=${OUT_DIR:-$(config_value training.output_dir 2>/dev/null || echo outputs/mac-poc)$([[ "$TEACHER" != rules && "${1:-}" == scoring-* ]] && echo "-$TEACHER" || true)}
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
need_train_data() {  # the training file named in CONFIG (scoring-*: in SCORING_DIR)
  local f
  case "${COMMAND:-}" in
    scoring-*) f="$SCORING_DIR/train.jsonl" ;;
    *) f=$(config_value data.train_file) ;;
  esac
  [[ -f "$f" ]] && return
  case "$f" in
    "$SCORING_DIR"/*) echo "No scoring dataset in $f - run: $0 scoring-data (TEACHER=$TEACHER)" ;;
    *) echo "No dataset in $f - run: $0 data ORDERS.zip" ;;
  esac
  exit 1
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

need_mlx_adapter() {
  [[ -f "$OUT_DIR/mlx/adapters.safetensors" ]] && return
  echo "No MLX adapter in $OUT_DIR/mlx - run: $0 ${1:-mlx-train}"; exit 1
}
adapter_base() {  # the model an MLX adapter was trained on
  python -c 'import json, sys; print(json.load(open(sys.argv[1]))["model"])' "$OUT_DIR/mlx/adapter_config.json"
}
port_in_use() { curl -s -o /dev/null "http://localhost:$PORT/v1/models"; }

cmd_serve() {
  need_mlx
  need_mlx_adapter "${1:-mlx-train}"
  local model
  model=$(adapter_base)
  say "Serving $model + the adapter in $OUT_DIR/mlx"
  echo "API: http://localhost:$PORT/v1 (OpenAI-compatible; model id: default_model)."
  if [[ "$TEACHER" == outcome ]]; then
    echo "In Order Experience Scoring: Settings > Provider > Fine-tuned airline model, learned from outcomes."
  else
    echo "In Order Experience Scoring: Settings > Provider > Fine-tuned airline model."
  fi
  echo "Leave this window open while you use it; Ctrl-C stops the server."
  keep_awake python -m finetune.mlx_serve --model "$model" --adapter-path "$OUT_DIR/mlx" --port "$PORT"
}

need_app() {
  command -v node >/dev/null 2>&1 || { echo "Node.js is needed: https://nodejs.org (or: brew install node)"; exit 1; }
  [[ -f "$SCORING_APP/eval/export-training.mjs" ]] && return
  echo "Order Experience Scoring not found in $SCORING_APP (or it lacks eval/export-training.mjs)."
  echo "Clone it next to this folder, on the branch with the fine-tuned model support:"
  echo "  git clone -b claude/finetuned-airline-model https://github.com/jerrymatjacob999/My-Projects.git ../My-Projects"
  echo "or set SCORING_APP to its order-experience-scoring folder."
  exit 1
}

cmd_scoring_data() {
  need_app
  [[ -f "$DATA_DIR/split_orders.json" ]] || { echo "No $DATA_DIR/split_orders.json - run: $0 data ORDERS.zip"; exit 1; }
  local export_args=(--data "$(abspath "$RAW_DIR")" --splits "$(abspath "$DATA_DIR/split_orders.json")"
    --out "$(abspath "$SCORING_DIR")")
  if [[ "$TEACHER" == claude || "$TEACHER" == outcome ]]; then
    if [[ -z "${ANTHROPIC_API_KEY:-}${LLM_API_KEY:-}" ]]; then
      echo "TEACHER=$TEACHER needs an Anthropic API key in ANTHROPIC_API_KEY."
      echo "Create one at https://console.anthropic.com (API keys), then in this window:"
      echo "  export ANTHROPIC_API_KEY=...   (it stays in this window only)"
      exit 1
    fi
    export_args+=(--teacher "$TEACHER" --model "$TEACHER_MODEL" --effort "$TEACHER_EFFORT")
    [[ -n "${TEACHER_BASE_URL:-}" ]] && export_args+=(--base-url "$TEACHER_BASE_URL")
    if [[ "$TEACHER" == outcome ]]; then
      say "Claude ($TEACHER_MODEL, effort $TEACHER_EFFORT) explains each training order's known outcome (no rule-based scores)"
    else
      say "Claude ($TEACHER_MODEL, effort $TEACHER_EFFORT) writes the answers for the training orders"
    fi
    (cd "$SCORING_APP" && node eval/export-training.mjs "${export_args[@]}" --estimate)
    echo "Spending stops at \$$BUDGET_USD (BUDGET_USD). Saved answers are never paid for twice."
    if [[ "${YES:-}" != 1 ]]; then
      [[ -t 0 ]] || { echo "Re-run with YES=1 to start."; exit 1; }
      read -r -p "Start? [y/N] " reply
      [[ "$reply" == [yY]* ]] || { echo "Nothing was sent."; exit 0; }
    fi
    export_args+=(--yes --budget-usd "$BUDGET_USD")
  else
    say "Scoring examples from $RAW_DIR (same train/validation/test orders as $DATA_DIR)"
  fi
  (cd "$SCORING_APP" && keep_awake node eval/export-training.mjs "${export_args[@]}")
  say "Mixing in 20% of the order-question examples, so the model keeps what it learned"
  python -m finetune.airline.experience_data --dir "$SCORING_DIR" --mix "$DATA_DIR/train.jsonl" \
    --mix-fraction 0.2
}

cmd_scoring_eval() {
  need_mlx; need_app
  need_mlx_adapter scoring-train
  [[ -f "$SCORING_DIR/test_index.csv" ]] || { echo "No $SCORING_DIR/test_index.csv - run: $0 scoring-data"; exit 1; }
  if port_in_use; then
    echo "Something already answers on port $PORT (a 'serve' window?). Stop it, or use another port: PORT=8091 $0 scoring-eval"
    exit 1
  fi
  local out model n raw index
  out=$(abspath "$OUT_DIR/scoring_eval")
  raw=$(abspath "$RAW_DIR")
  index=$(abspath "$SCORING_DIR/test_index.csv")
  mkdir -p "$out"
  model=$(adapter_base)
  n=$(($(wc -l < "$SCORING_DIR/test_index.csv") - 1))
  say "Starting the model server ($model + $OUT_DIR/mlx; log: $out/server.log)"
  python -m finetune.mlx_serve --model "$model" --adapter-path "$OUT_DIR/mlx" --port "$PORT" \
    > "$out/server.log" 2>&1 &
  SERVER_PID=$!
  trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT
  for _ in $(seq 1 300); do
    port_in_use && break
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "The model server stopped:"; tail -20 "$out/server.log"; exit 1; }
    sleep 1
  done
  port_in_use || { echo "The model server did not start within 5 minutes; see $out/server.log"; exit 1; }
  app_run() {  # app_run NAME ENGINE-FLAGS...: one evaluation run of the app on the test orders
    local name=$1; shift
    (cd "$SCORING_APP" && node eval/run.mjs --data "$raw" --index "$index" "$@" \
      --trials 1 --perturb none \
      --name "$name" --out "$out/$name.json")
  }
  say "The fine-tuned model scores the $n held-out test orders"
  local engine=finetuned
  [[ "$TEACHER" == outcome ]] && engine=learned   # the prompt it was trained on: no reference scores
  keep_awake app_run finetuned --engine "$engine" --base-url "http://localhost:$PORT/v1" \
    --max-tokens 4000 --concurrency 1
  say "The app's rule-based scorer scores the same orders"
  app_run rules --engine offline
  say "Report"
  (cd "$SCORING_APP" && node eval/report.mjs --run "$out/finetuned.json" --baseline "$out/rules.json" \
    --out "$out/report")
  [[ -f "$out/report/summary.md" ]] && cat "$out/report/summary.md"
  echo
  echo "Full report: open $out/report/report.html"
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

abspath() { python -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1"; }

need_mlx() {
  python -c 'import mlx_lm' 2>/dev/null || { echo "MLX is not installed - run: $0 mlx-setup"; exit 1; }
}

cmd_mlx_speedtest() {
  need_train_data; need_mlx
  say "MLX speed test: ${STEPS:-3} training steps (no evaluation)"
  # shellcheck disable=SC2086
  keep_awake python -m finetune.mlx_train --config "$CONFIG" --max-steps "${STEPS:-3}" --no-eval \
    --set "training.output_dir=$OUT_DIR-speedtest" $TRAIN_ARGS
}

cmd_mlx_train() {
  need_train_data; need_mlx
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
  local pattern="finetune\.(train|mlx_train|mlx_serve|airline\.)"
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

COMMAND=${1:-}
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
  scoring-data) cmd_scoring_data ;;
  scoring-speedtest) cmd_mlx_speedtest ;;
  scoring-train) cmd_mlx_train ;;
  scoring-eval) cmd_scoring_eval ;;
  scoring-serve) cmd_serve scoring-train ;;
  ask) shift; cmd_ask "$@" ;;
  *) sed -n '2,60p' "$0"; exit 1 ;;
esac
