"""Train a deterministic, CPU-only toy linear regressor using the stdlib.

The seeded data follows y = 2.5*x - 0.75 plus Gaussian noise (stddev 0.05).
Defaults should learn weight 2.5 +/- 0.05 and bias -0.75 +/- 0.02, with
held-out mean squared error below 0.01. This is a numerical demonstration,
not a benchmark. Both the learned model and measured metrics are JSON.

Run: python3 examples/demo_train.py --output-dir outputs/demo
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def make_dataset(seed: int, samples: int = 128) -> list[tuple[float, float]]:
    rng = random.Random(seed)
    data = []
    for _ in range(samples):
        x = rng.uniform(-1.0, 1.0)
        y = 2.5 * x - 0.75 + rng.gauss(0.0, 0.05)
        data.append((x, y))
    return data


def mean_squared_error(
    data: list[tuple[float, float]], weight: float, bias: float
) -> float:
    return sum((weight * x + bias - y) ** 2 for x, y in data) / len(data)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.1)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not 0.0 < args.lr <= 1.0:
        parser.error("--lr must be in (0, 1]")
    return args


def main() -> None:
    args = parse_args()
    training_data = make_dataset(args.seed)
    evaluation_data = make_dataset(args.seed + 1)
    weight = bias = 0.0
    initial_mse = mean_squared_error(training_data, weight, bias)
    for _ in range(args.epochs):
        weight_gradient = bias_gradient = 0.0
        for x, y in training_data:
            residual = weight * x + bias - y
            weight_gradient += 2.0 * residual * x
            bias_gradient += 2.0 * residual
        weight -= args.lr * weight_gradient / len(training_data)
        bias -= args.lr * bias_gradient / len(training_data)

    model = {
        "model_type": "linear_regression",
        "weight": weight,
        "bias": bias,
        "training_seed": args.seed,
        "evaluation_seed": args.seed + 1,
        "training_samples": len(training_data),
        "evaluation_samples": len(evaluation_data),
        "epochs": args.epochs,
        "learning_rate": args.lr,
    }
    metrics = {
        "initial_training_mse": initial_mse,
        "training_mse": mean_squared_error(training_data, weight, bias),
        "evaluation_mse": mean_squared_error(evaluation_data, weight, bias),
        "training_samples": len(training_data),
        "evaluation_samples": len(evaluation_data),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, payload in (("model.json", model), ("metrics.json", metrics)):
        (args.output_dir / filename).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
