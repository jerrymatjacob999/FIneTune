"""Train a LoRA adapter.

    finetune-train --config configs/default.yaml [--set training.num_train_epochs=1 ...]

Set ``training.max_steps=10`` for a quick speed test: after a short run the script prints
how long the full training would take on this machine.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import time
from pathlib import Path

from .config import load_config


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--set", dest="overrides", nargs="*", default=[], metavar="KEY=VALUE",
                   help="Override config values, e.g. training.learning_rate=1e-4")
    p.add_argument("--resume", action="store_true",
                   help="Continue from the latest checkpoint in the output_dir, if there is one")
    return p.parse_args(argv)


def build_training_args(train_cfg: dict):
    from transformers import TrainingArguments

    cfg = dict(train_cfg)
    params = inspect.signature(TrainingArguments.__init__).parameters
    # Keep configs working across transformers 4.x and 5.x renames.
    if "eval_strategy" in cfg and "eval_strategy" not in params:
        cfg["evaluation_strategy"] = cfg.pop("eval_strategy")
    if "warmup_ratio" in cfg and "warmup_ratio" not in params:
        # transformers 5 takes a float in [0, 1) in warmup_steps as a ratio of total steps.
        ratio = cfg.pop("warmup_ratio")
        if not cfg.get("warmup_steps"):
            cfg["warmup_steps"] = ratio
    # YAML reads a bare `no` as false: `save_strategy: no` means the string "no".
    for key in [k for k in cfg if k.endswith("_strategy")]:
        if cfg[key] is False:
            cfg[key] = "no"
    # Only the eval loss is needed; never collect full-vocabulary logits during evaluation.
    cfg.setdefault("prediction_loss_only", True)
    unknown = sorted(k for k in cfg if k not in params)
    if unknown:
        raise ValueError(f"Unknown training options for this transformers version: {unknown}")
    return TrainingArguments(**cfg)


def answer_only_trainer_class():
    """A Trainer whose loss only computes logits where labels are set.

    The language-model head produces a score for every vocabulary entry (152k for Qwen) at
    every position. With long prompts and short answers almost all of that is thrown away
    by the loss. Passing ``logits_to_keep`` with the answer positions gives the same loss
    with a fraction of the memory: this is what lets long orders train on a 24 GB Mac.
    Models that do not support ``logits_to_keep`` fall back to the standard loss.
    """
    import torch.nn.functional as F
    from transformers import Trainer

    from .data import IGNORE_INDEX

    class AnswerOnlyTrainer(Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # We return a per-batch mean, so the Trainer must divide by the
            # gradient-accumulation steps (attribute names differ across versions).
            self.model_accepts_loss_kwargs = False
            self.loss_is_scaled_for_ga = False
            self._answer_only = True

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.get("labels")
            if not self._answer_only or labels is None:
                return super().compute_loss(model, inputs, return_outputs)
            shifted = labels[:, 1:]
            mask = shifted.ne(IGNORE_INDEX)
            positions = mask.any(dim=0).nonzero(as_tuple=True)[0]
            if positions.numel() == 0:
                return super().compute_loss(model, inputs, return_outputs)
            model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
            try:
                outputs = model(**model_inputs, logits_to_keep=positions)
            except TypeError:
                self._answer_only = False
                print("[train] model does not support logits_to_keep; using the standard loss")
                return super().compute_loss(model, inputs, return_outputs)
            logits = outputs.logits
            if logits.shape[1] != positions.numel():  # argument ignored: select manually
                logits = logits[:, positions]
            targets = shifted[:, positions]
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                targets.reshape(-1).to(logits.device),
                ignore_index=IGNORE_INDEX,
                reduction="sum",
            ) / mask.sum().clamp(min=1).to(logits.device)
            return (loss, outputs) if return_outputs else loss

    return AnswerOnlyTrainer


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config, args.overrides)

    from transformers import Trainer, set_seed

    from .data import PaddingCollator, load_datasets
    from .device import describe
    from .model import load_model, load_tokenizer

    print(f"[train] device: {describe()}")
    train_cfg = dict(cfg["training"])
    set_seed(train_cfg.get("seed", 42))

    tokenizer = load_tokenizer(cfg["model"])
    train_ds, eval_ds = load_datasets(cfg["data"], tokenizer, seed=train_cfg.get("seed", 42))
    if eval_ds is None:
        train_cfg["eval_strategy"] = "no"
        train_cfg["load_best_model_at_end"] = False
    model = load_model(cfg["model"], cfg.get("lora"))
    if train_cfg.get("gradient_checkpointing"):
        train_cfg.setdefault("gradient_checkpointing_kwargs", {"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()  # needed for LoRA + checkpointing

    output_dir = Path(train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    trainer_cls = answer_only_trainer_class() if cfg.get("answer_only_logits", True) else Trainer
    trainer = trainer_cls(
        model=model,
        args=build_training_args(train_cfg),
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=PaddingCollator(tokenizer.pad_token_id),
    )
    resume_from = None
    if args.resume:
        from transformers.trainer_utils import get_last_checkpoint

        resume_from = get_last_checkpoint(str(output_dir))
        print(f"[train] resuming from {resume_from}" if resume_from
              else "[train] no checkpoint found; starting from scratch")
    started = time.time()
    trainer.train(resume_from_checkpoint=resume_from)
    elapsed = time.time() - started
    first_step = int(Path(resume_from).name.split("-")[-1]) if resume_from else 0
    report_speed(trainer, train_cfg, len(train_ds), elapsed, first_step)

    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    if eval_ds is not None:
        metrics = trainer.evaluate()
        trainer.save_metrics("eval", metrics)
        print(json.dumps(metrics, indent=2))
    print(f"Saved adapter to {final_dir}")


def report_speed(
    trainer, train_cfg: dict, n_examples: int, elapsed: float, first_step: int = 0
) -> None:
    steps_done = max(trainer.state.global_step - first_step, 1)
    per_step = elapsed / steps_done
    batch = train_cfg.get("per_device_train_batch_size", 1) * train_cfg.get(
        "gradient_accumulation_steps", 1
    )
    full_steps = math.ceil(n_examples / batch) * train_cfg.get("num_train_epochs", 1)
    print(f"[train] {steps_done} optimizer steps in {elapsed / 60:.1f} min "
          f"({per_step:.1f} s/step, {n_examples} training examples)")
    if train_cfg.get("max_steps", -1) > 0 and first_step == 0 and steps_done < full_steps:
        epochs = train_cfg.get("num_train_epochs", 1)
        print(f"[train] estimated time for the full run ({full_steps} steps, {epochs} epochs): "
              f"{per_step * full_steps / 3600:.1f} h (first steps include start-up time, so "
              "this is a slight overestimate)")


if __name__ == "__main__":
    main()
