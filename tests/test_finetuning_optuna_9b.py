"""Testes do Optuna + fine-tuning isolado do 9B, sem GPU."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import ada_llm.training.finetuning_optuna_9b as of


class ArgvTests(unittest.TestCase):
    def test_search_uses_9b_and_own_study(self):
        args = of.parse_args([])
        argv = of.search_argv(args)
        self.assertIn("unsloth/Qwen3.5-9B", argv)
        self.assertEqual(argv[argv.index("--study-name") + 1], "qwen35-9b-isolado")

    def test_finetune_receives_best_params_and_defaults(self):
        args = of.parse_args(["--final-seeds", "7"])
        params = {"num_train_epochs": 3, "learning_rate": 1e-4, "warmup_ratio": 0.05, "logging_steps": 5}
        argv = of.finetune_argv(params, 7, Path("x"), args)
        start = argv.index("ada_llm.training.finetune_9b") + 1
        flags = argv[start:]
        pairs = dict(zip(flags[::2], flags[1::2]))
        self.assertEqual(pairs["--epochs"], "3")
        self.assertEqual(pairs["--seed"], "7")
        self.assertEqual(pairs["--lr-scheduler-type"], "linear")
        self.assertNotIn("--logging-steps", pairs)

    def test_rejects_bad_seeds(self):
        with self.assertRaises(SystemExit):
            of.parse_args(["--final-seeds", "a,b"])


class SummaryTests(unittest.TestCase):
    def test_mean_and_std_over_seeds(self):
        with TemporaryDirectory() as tmp:
            for seed, loss in ((1, 1.0), (2, 1.2)):
                out = Path(tmp) / f"seed-{seed}"
                out.mkdir()
                (out / "eval_results.json").write_text(json.dumps({"eval_loss": loss}))
            runs = [{"seed": s, "eval_loss": of.read_eval_loss(Path(tmp) / f"seed-{s}")} for s in (1, 2, 3)]
        best = {"trial": 4, "final_eval_loss": 0.9, "params": {}}
        summary = of.summarize(best, runs)
        self.assertAlmostEqual(summary["final_media"], 1.1)
        self.assertIsNone(runs[2]["eval_loss"])


if __name__ == "__main__":
    unittest.main()
