"""Evaluate an explicitly supplied, already downloaded demo model.

Run training and download its artifacts first; no launcher job dependency is
implied. Pass the actual downloaded model.json path to --model. With no seed
override, evaluation reproduces metrics.json's evaluation_mse.

Run: python3 examples/demo_eval.py --model outputs/demo/model.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from demo_train import make_dataset, mean_squared_error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/demo/evaluation.json"))
    parser.add_argument(
        "--seed", type=int, help="Use a different synthetic evaluation split"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = json.loads(args.model.read_text(encoding="utf-8"))
    seed = model["evaluation_seed"] if args.seed is None else args.seed
    data = make_dataset(seed, model["evaluation_samples"])
    metrics = {
        "evaluation_mse": mean_squared_error(data, model["weight"], model["bias"]),
        "evaluation_samples": len(data),
        "evaluation_seed": seed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
