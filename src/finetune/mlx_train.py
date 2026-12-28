"""Train a LoRA adapter with Apple MLX (Apple Silicon Macs).

    python -m finetune.mlx_train --config configs/mac-poc-0.5b.yaml [--set key=value ...]

Reads the same YAML config as ``finetune-train`` (model, lora, data, training), so both
engines train the same model on the same data with the same settings:

* the data is tokenized by ``finetune.data`` and the loss covers every assistant answer
  in a multi-turn conversation (mlx-lm's own trainer only covers the last one);
* like the PyTorch trainer, the vocabulary scores are only computed at answer positions;
* ``model.name_or_path`` is the base model; ``mlx.model`` may name an MLX-format model to
  train instead, e.g. ``mlx-community/Qwen2.5-1.5B-Instruct-4bit`` (QLoRA on a Mac).

Output, in ``<training.output_dir>/mlx``: ``adapters.safetensors`` + ``adapter_config.json``
(mlx-lm format: works with ``mlx_lm.generate --adapter-path`` and ``mlx_lm.fuse``),
checkpoints for ``--resume``, and ``train_log.jsonl``. ``--fuse DIR`` merges the adapter
into the base model and saves it in Hugging Face format, which ``airline-eval`` and
``airline-ask`` load like any model.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

from .config import load_config
from .data import IGNORE_INDEX, tokenize_record

PAD_MULTIPLE = 64  # pad shapes to fewer distinct sizes


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default="configs/mac-poc-0.5b.yaml")
    p.add_argument("--set", dest="overrides", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--max-steps", type=int, default=None,
                   help="Stop after this many optimizer steps (speed test)")
    p.add_argument("--resume", action="store_true",
                   help="Continue from the latest checkpoint in <output_dir>/mlx")
    p.add_argument("--no-eval", action="store_true", help="Skip validation")
    p.add_argument("--fuse", metavar="DIR", default=None,
                   help="Instead of training: merge the trained adapter into the base model "
                        "and save it to DIR in Hugging Face format")
    return p.parse_args(argv)


# ----------------------------------------------------------------------------- data


def load_examples(path: str, hf_tokenizer, max_length: int) -> tuple[list[dict], int]:
    """Tokenize a JSONL file; examples longer than max_length are dropped (not truncated)."""
    examples, dropped = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = tokenize_record(json.loads(line), hf_tokenizer, 10**9)
            ids, labels = rec["input_ids"], rec["labels"]
            if len(ids) > max_length:
                dropped += 1
                continue
            # position i predicts token i+1: keep positions whose next token is an answer token
            positions = [i for i in range(len(ids) - 1) if labels[i + 1] != IGNORE_INDEX]
            if positions:
                examples.append({"ids": ids, "positions": positions})
    return examples, dropped


def _pad(n: int) -> int:
    return max(PAD_MULTIPLE, math.ceil(n / PAD_MULTIPLE) * PAD_MULTIPLE)


def to_batch(example: dict, pad_id: int):
    """Inputs, the answer positions and their targets, padded to fixed multiples.

    Padding goes at the end, so (causal attention) it never affects real positions;
    padded answer slots get weight 0.
    """
    import mlx.core as mx

    ids, pos = example["ids"], example["positions"]
    inputs = ids[:-1]
    n_in, n_pos = _pad(len(inputs)), _pad(len(pos))
    inputs = inputs + [pad_id] * (n_in - len(inputs))
    targets = [ids[p + 1] for p in pos] + [pad_id] * (n_pos - len(pos))
    weights = [1.0] * len(pos) + [0.0] * (n_pos - len(pos))
    positions = pos + [0] * (n_pos - len(pos))
    return (mx.array([inputs]), mx.array(positions), mx.array([targets]),
            mx.array([weights], dtype=mx.float32))


# ----------------------------------------------------------------------------- model


def _hidden_and_head(model):
    """Return (backbone, head) if the model has the usual mlx-lm layout, else None."""
    backbone = getattr(model, "model", None)
    if backbone is None or not hasattr(backbone, "embed_tokens"):
        return None
    if hasattr(model, "lm_head"):
        return backbone, model.lm_head
    return backbone, backbone.embed_tokens.as_linear


def make_loss(model):
    import mlx.core as mx
    import mlx.nn as nn

    split = _hidden_and_head(model)
    if split is None:
        print("[mlx] unknown model layout: computing logits at every position")

    def loss_fn(model, inputs, positions, targets, weights):
        if split is not None:
            backbone, head = _hidden_and_head(model)
            hidden = backbone(inputs)[:, positions]
            logits = head(hidden)
        else:
            logits = model(inputs)[:, positions]
        ce = nn.losses.cross_entropy(logits.astype(mx.float32), targets) * weights
        return ce.sum() / mx.maximum(weights.sum(), 1.0)

    return loss_fn


def lora_keys(model, target_modules: list[str] | None) -> list[str]:
    """Module paths inside a transformer block whose last name is in target_modules."""
    import mlx.nn as nn

    keys = set()
    for name, module in model.layers[0].named_modules():
        if isinstance(module, (nn.Linear, nn.QuantizedLinear)):
            if target_modules is None or name.split(".")[-1] in target_modules:
                keys.add(name)
    if not keys:
        raise ValueError(f"No layers match lora.target_modules={target_modules}")
    return sorted(keys)


def adapter_config(cfg: dict, model_name: str, num_layers: int, keys: list[str]) -> dict:
    lora = cfg.get("lora") or {}
    rank = lora.get("r", 16)
    return {
        "model": model_name,
        "fine_tune_type": "lora",
        "num_layers": num_layers,
        "lora_parameters": {
            "rank": rank,
            "scale": lora.get("alpha", 2 * rank) / rank,  # same scaling as PEFT: alpha / r
            "dropout": lora.get("dropout", 0.0),
            "keys": keys,
        },
    }


def mlx_model_name(cfg: dict) -> str:
    return (cfg.get("mlx") or {}).get("model") or cfg["model"]["name_or_path"]


# ----------------------------------------------------------------------------- training


def lr_schedule(lr: float, total_steps: int, warmup_ratio: float, kind: str):
    import mlx.optimizers as optim

    warmup = int(total_steps * warmup_ratio) if warmup_ratio < 1 else int(warmup_ratio)
    if kind == "cosine":
        main = optim.cosine_decay(lr, max(total_steps - warmup, 1), 0.0)
    elif kind == "linear":
        main = optim.linear_schedule(lr, 0.0, max(total_steps - warmup, 1))
    else:
        main = lambda step: lr  # noqa: E731
    if warmup <= 0:
        return main
    return optim.join_schedules([optim.linear_schedule(0.0, lr, warmup), main], [warmup])


def save_checkpoint(out: Path, step: int, model, optimizer, state: dict):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    ckpt = out / f"checkpoint-{step}"
    ckpt.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(ckpt / "adapters.safetensors"),
                        dict(tree_flatten(model.trainable_parameters())))
    mx.save_safetensors(str(ckpt / "optimizer.safetensors"), dict(tree_flatten(optimizer.state)))
    (ckpt / "state.json").write_text(json.dumps({"step": step, **state}, indent=2))
    return ckpt


def latest_checkpoint(out: Path) -> Path | None:
    ckpts = [p for p in out.glob("checkpoint-*") if (p / "state.json").exists()]
    return max(ckpts, key=lambda p: int(p.name.split("-")[-1]), default=None)


def evaluate(model, loss_fn, examples, pad_id) -> float:
    import mlx.core as mx

    total, count = 0.0, 0
    for ex in examples:
        loss = loss_fn(model, *to_batch(ex, pad_id))
        n = len(ex["positions"])
        total += loss.item() * n
        count += n
        mx.clear_cache()
    return total / max(count, 1)


def train(cfg: dict, args) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_map, tree_unflatten
    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers

    try:
        from mlx_lm.utils import maybe_set_recommended_wired_limit
    except ImportError:  # older mlx-lm
        maybe_set_recommended_wired_limit = None

    train_cfg, data_cfg = cfg["training"], cfg["data"]
    out = Path(train_cfg["output_dir"]) / "mlx"
    out.mkdir(parents=True, exist_ok=True)
    seed = train_cfg.get("seed", 42)
    mx.random.seed(seed)
    print(f"[mlx] device: {mx.default_device()}")

    name = mlx_model_name(cfg)
    model, tokenizer = load(name)
    hf_tok = getattr(tokenizer, "_tokenizer", tokenizer)
    pad_id = hf_tok.pad_token_id if hf_tok.pad_token_id is not None else hf_tok.eos_token_id

    max_length = data_cfg.get("max_length", 2048)
    train_ex, dropped = load_examples(data_cfg["train_file"], hf_tok, max_length)
    print(f"[data] {len(train_ex)} training examples; dropped {dropped} longer than "
          f"max_length={max_length}")
    val_ex = []
    if data_cfg.get("eval_file") and not args.no_eval:
        val_ex, vdrop = load_examples(data_cfg["eval_file"], hf_tok, max_length)
        print(f"[data] {len(val_ex)} validation examples (dropped {vdrop})")

    model.freeze()
    keys = lora_keys(model, (cfg.get("lora") or {}).get("target_modules"))
    acfg = adapter_config(cfg, name, len(model.layers), keys)
    linear_to_lora_layers(model, acfg["num_layers"], acfg["lora_parameters"])
    (out / "adapter_config.json").write_text(json.dumps(acfg, indent=2))
    n_train = sum(v.size for _, v in _flat(model.trainable_parameters()))
    n_all = sum(v.size for _, v in _flat(model.parameters()))
    print(f"trainable params: {n_train:,} || all params: {n_all:,} || "
          f"trainable%: {100 * n_train / n_all:.4f}")

    if train_cfg.get("gradient_checkpointing"):
        from mlx_lm.tuner.trainer import grad_checkpoint

        grad_checkpoint(model.layers[0])

    accum = train_cfg.get("gradient_accumulation_steps", 1)
    epochs = train_cfg.get("num_train_epochs", 1)
    steps_per_epoch = math.ceil(len(train_ex) / accum)
    total_steps = steps_per_epoch * epochs
    if args.max_steps:
        total_steps_planned, total_steps = total_steps, min(total_steps, args.max_steps)
    else:
        total_steps_planned = total_steps
    schedule = lr_schedule(float(train_cfg.get("learning_rate", 2e-4)), total_steps_planned,
                           train_cfg.get("warmup_ratio", 0.0),
                           train_cfg.get("lr_scheduler_type", "cosine"))
    optimizer = optim.AdamW(learning_rate=schedule,
                            weight_decay=float(train_cfg.get("weight_decay", 0.0)))
    optimizer.init(model.trainable_parameters())

    loss_fn = make_loss(model)
    loss_and_grad = nn.value_and_grad(model, loss_fn)

    # Fixed, seeded order per epoch, so a resumed run continues exactly where it stopped.
    order = []
    for epoch in range(epochs):
        idx = list(range(len(train_ex)))
        random.Random(seed + epoch).shuffle(idx)
        order += idx
    start_step, best = 0, {"val_loss": None, "step": None}
    if args.resume and (ckpt := latest_checkpoint(out)):
        state = json.loads((ckpt / "state.json").read_text())
        model.load_weights(list(mx.load(str(ckpt / "adapters.safetensors")).items()),
                           strict=False)
        optimizer.state = tree_unflatten(list(mx.load(str(ckpt / "optimizer.safetensors")).items()))
        start_step = state["step"]
        best = state.get("best", best)
        print(f"[mlx] resuming from {ckpt} (step {start_step})")
    elif args.resume:
        print("[mlx] no checkpoint found; starting from scratch")

    eval_every = train_cfg.get("eval_steps") or 0
    save_every = train_cfg.get("save_steps") or eval_every
    log_every = train_cfg.get("logging_steps", 5)
    if maybe_set_recommended_wired_limit is not None:
        maybe_set_recommended_wired_limit()

    print(f"[mlx] {total_steps} optimizer steps ({epochs} epoch(s) x {steps_per_epoch}), "
          f"{accum} examples per step")
    log = open(out / "train_log.jsonl", "a", encoding="utf-8")
    model.train()
    started = time.time()
    window_loss, window_n, window_t = 0.0, 0, time.time()
    for step in range(start_step, total_steps):
        grads, step_loss = None, 0.0
        batch_ids = order[step * accum:(step + 1) * accum]
        for i in batch_ids:
            loss, g = loss_and_grad(model, *to_batch(train_ex[i], pad_id))
            grads = g if grads is None else tree_map(lambda a, b: a + b, grads, g)
            mx.eval(loss, grads)
            step_loss += loss.item()
        scale = 1.0 / len(batch_ids)
        grads = tree_map(lambda a, k=scale: a * k, grads)
        optimizer.update(model, grads)
        mx.eval(model.trainable_parameters(), optimizer.state)
        mx.clear_cache()  # keep memory from building up between steps
        del grads

        window_loss += step_loss / len(batch_ids)
        window_n += 1
        done = step + 1
        if done % log_every == 0 or done == total_steps:
            secs = (time.time() - window_t) / window_n
            entry = {"step": done, "loss": round(window_loss / window_n, 4),
                     "lr": float(optimizer.learning_rate.item()), "s_per_step": round(secs, 1),
                     "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2)}
            print(f"[mlx] step {done}/{total_steps} loss {entry['loss']:.4f} "
                  f"lr {entry['lr']:.2e} {secs:.1f} s/step "
                  f"peak memory {entry['peak_memory_gb']:.1f} GB", flush=True)
            log.write(json.dumps(entry) + "\n")
            log.flush()
            window_loss, window_n, window_t = 0.0, 0, time.time()

        is_eval = val_ex and eval_every and (done % eval_every == 0 or done == total_steps)
        if is_eval and not args.max_steps:
            model.eval()
            val_loss = evaluate(model, loss_fn, val_ex, pad_id)
            model.train()
            print(f"[mlx] step {done}: eval_loss {val_loss:.4f}", flush=True)
            log.write(json.dumps({"step": done, "eval_loss": round(val_loss, 4)}) + "\n")
            log.flush()
            if best["val_loss"] is None or val_loss < best["val_loss"]:
                best = {"val_loss": val_loss, "step": done}
                mx.save_safetensors(str(out / "best_adapters.safetensors"),
                                    dict(_flat(model.trainable_parameters())))
        if save_every and done % save_every == 0 and done < total_steps:
            save_checkpoint(out, done, model, optimizer, {"best": best})
            for old in sorted(out.glob("checkpoint-*"),
                              key=lambda p: int(p.name.split("-")[-1]))[:-2]:
                shutil.rmtree(old)

    elapsed = time.time() - started
    mx.save_safetensors(str(out / "adapters.safetensors"),
                        dict(_flat(model.trainable_parameters())))
    if best["step"] is not None and (out / "best_adapters.safetensors").exists():
        # Like load_best_model_at_end: the adapter that is used is the best on validation.
        shutil.copy(out / "best_adapters.safetensors", out / "adapters.safetensors")
        print(f"[mlx] using the best checkpoint on validation: step {best['step']} "
              f"(eval_loss {best['val_loss']:.4f})")
    steps_run = max(total_steps - start_step, 1)
    per_step = elapsed / steps_run
    print(f"[mlx] {steps_run} optimizer steps in {elapsed / 60:.1f} min "
          f"({per_step:.1f} s/step, {len(train_ex)} training examples)")
    if args.max_steps and start_step == 0 and total_steps < total_steps_planned:
        print(f"[mlx] estimated time for the full run ({total_steps_planned} steps, {epochs} "
              f"epoch(s)): {per_step * total_steps_planned / 3600:.1f} h, plus validation "
              "(first steps include start-up time, so this is a slight overestimate)")
    print(f"Saved adapter to {out}")


def _flat(tree):
    from mlx.utils import tree_flatten

    return tree_flatten(tree)


def fuse(cfg: dict, target: str) -> None:
    """Merge the trained adapter into the base model and save it in Hugging Face format
    (the same steps as ``mlx_lm fuse --dequantize``)."""
    from mlx.utils import tree_unflatten
    from mlx_lm import load
    from mlx_lm.utils import dequantize_model, save

    adapter_dir = Path(cfg["training"]["output_dir"]) / "mlx"
    if not (adapter_dir / "adapters.safetensors").exists():
        raise SystemExit(f"No trained adapter in {adapter_dir}: train first")
    name = mlx_model_name(cfg)
    model, tokenizer, config = load(name, adapter_path=str(adapter_dir), return_config=True)
    quantized = bool(config.get("quantization"))
    fused = [(n, m.fuse(dequantize=quantized)) for n, m in model.named_modules()
             if hasattr(m, "fuse")]
    if fused:
        model.update_modules(tree_unflatten(fused))
    if quantized:  # transformers can't read MLX 4-bit weights: save full precision
        model = dequantize_model(model)
        config.pop("quantization", None)
        config.pop("quantization_config", None)
    save(target, name, model, tokenizer, config, donate_model=False)
    print(f"Saved the fine-tuned model (Hugging Face format) to {target}")


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    if args.fuse:
        fuse(cfg, args.fuse)
    else:
        train(cfg, args)


if __name__ == "__main__":
    main()
