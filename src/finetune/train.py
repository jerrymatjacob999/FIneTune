"""Train a LoRA adapter.

    finetune-train --config configs/default.yaml [--set training.num_train_epochs=1 ...]
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

from .config import load_config


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--set", dest="overrides", nargs="*", default=[], metavar="KEY=VALUE",
                   help="Override config values, e.g. training.learning_rate=1e-4")
    return p.parse_args(argv)


def build_training_args(train_cfg: dict):
    from transformers import TrainingArguments

    cfg = dict(train_cfg)
    # `evaluation_strategy` was renamed to `eval_strategy`; support either transformers version.
    params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in cfg and "eval_strategy" not in params:
        cfg["evaluation_strategy"] = cfg.pop("eval_strategy")
    return TrainingArguments(**cfg)


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config, args.overrides)

    from transformers import Trainer, set_seed

    from .data import PaddingCollator, load_datasets
    from .model import load_model, load_tokenizer

    train_cfg = dict(cfg["training"])
    set_seed(train_cfg.get("seed", 42))

    tokenizer = load_tokenizer(cfg["model"])
    train_ds, eval_ds = load_datasets(cfg["data"], tokenizer, seed=train_cfg.get("seed", 42))
    if eval_ds is None:
        train_cfg["eval_strategy"] = "no"
    model = load_model(cfg["model"], cfg.get("lora"))

    output_dir = Path(train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    trainer = Trainer(
        model=model,
        args=build_training_args(train_cfg),
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=PaddingCollator(tokenizer.pad_token_id),
    )
    trainer.train()

    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    if eval_ds is not None:
        metrics = trainer.evaluate()
        trainer.save_metrics("eval", metrics)
        print(json.dumps(metrics, indent=2))
    print(f"Saved adapter to {final_dir}")


if __name__ == "__main__":
    main()
