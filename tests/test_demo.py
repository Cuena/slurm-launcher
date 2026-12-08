from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class NumericalDemoTests(unittest.TestCase):
    def test_stdlib_training_and_saved_model_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def run(script: str, *args: str) -> None:
                subprocess.run(
                    [sys.executable, "-S", str(EXAMPLES / script), *args],
                    cwd=root,
                    check=True,
                    capture_output=True,
                    text=True,
                )

            run("demo_train.py", "--output-dir", "first")
            run("demo_train.py", "--output-dir", "second")
            for filename in ("model.json", "metrics.json"):
                self.assertEqual(
                    (root / "first" / filename).read_bytes(),
                    (root / "second" / filename).read_bytes(),
                )

            model_path = root / "first" / "model.json"
            model = json.loads(model_path.read_text())
            metrics = json.loads((root / "first" / "metrics.json").read_text())
            self.assertAlmostEqual(model["weight"], 2.5, delta=0.05)
            self.assertAlmostEqual(model["bias"], -0.75, delta=0.02)
            self.assertLess(metrics["evaluation_mse"], 0.01)
            self.assertGreater(metrics["evaluation_mse"], 0.0)
            self.assertLess(
                metrics["training_mse"], metrics["initial_training_mse"] / 100
            )

            run(
                "demo_eval.py",
                "--model", str(model_path),
                "--output", "evaluation.json",
            )
            evaluation = json.loads((root / "evaluation.json").read_text())
            self.assertEqual(evaluation["evaluation_mse"], metrics["evaluation_mse"])
            self.assertEqual(evaluation["evaluation_samples"], model["evaluation_samples"])

            # A changed model must change the score: evaluation really loads it.
            model["weight"] = 0.0
            model["bias"] = 0.0
            altered_model = root / "altered-model.json"
            altered_model.write_text(json.dumps(model))
            run(
                "demo_eval.py",
                "--model", str(altered_model),
                "--output", "altered-evaluation.json",
            )
            altered = json.loads((root / "altered-evaluation.json").read_text())
            self.assertGreater(altered["evaluation_mse"], evaluation["evaluation_mse"] * 100)
