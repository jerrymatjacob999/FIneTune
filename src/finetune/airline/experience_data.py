"""Training data for scoring order experiences, as the Order Experience Scoring app asks.

The app's export (``node eval/export-training.mjs`` in that project) writes one chat per order:
the exact request the app sends to a model (system prompt, scoring message, tool definition)
and the answer to learn. This step mixes those with a share of the order-question examples the
model was trained on before (``finetune.airline.oneorder_build``), so it keeps that knowledge:

    python -m finetune.airline.experience_data --dir data/scoring_mac \\
        --mix data/oneorder_mac/train.jsonl --mix-fraction 0.2

Reads ``<dir>/scoring_train.jsonl`` and ``scoring_val.jsonl``; writes ``<dir>/train.jsonl``
(scoring + mixed-in examples, shuffled), ``val.jsonl`` (scoring only, so the validation loss
measures scoring) and ``mix_stats.json``.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def read_jsonl(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f if line.strip()]


def build(
    directory: Path, mix: Path | None = None, mix_fraction: float = 0.2, seed: int = 42
) -> dict:
    scoring_train = read_jsonl(directory / "scoring_train.jsonl")
    scoring_val = read_jsonl(directory / "scoring_val.jsonl")
    if not scoring_train:
        raise SystemExit(f"No scoring examples in {directory / 'scoring_train.jsonl'}")
    rng = random.Random(seed)
    mixed: list[str] = []
    if mix is not None and mix_fraction > 0:
        pool = read_jsonl(mix)
        mixed = rng.sample(pool, min(len(pool), round(len(pool) * mix_fraction)))
    train = scoring_train + mixed
    rng.shuffle(train)
    (directory / "train.jsonl").write_text("\n".join(train) + "\n", encoding="utf-8")
    (directory / "val.jsonl").write_text("\n".join(scoring_val) + "\n", encoding="utf-8")
    stats = {
        "scoring_train": len(scoring_train),
        "mixed_in": len(mixed),
        "mixed_from": str(mix) if mix else None,
        "train": len(train),
        "val": len(scoring_val),
    }
    (directory / "mix_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dir", type=Path, required=True, help="folder with the app's export")
    p.add_argument("--mix", type=Path, help="earlier training file to mix in (train.jsonl)")
    p.add_argument("--mix-fraction", type=float, default=0.2, help="share of --mix to use")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    s = build(args.dir, args.mix, args.mix_fraction, args.seed)
    print(
        f"train.jsonl: {s['scoring_train']} scoring + {s['mixed_in']} order-question examples; "
        f"val.jsonl: {s['val']} scoring examples"
    )


if __name__ == "__main__":
    main()
