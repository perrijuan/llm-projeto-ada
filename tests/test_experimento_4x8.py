"""Experimento 4x8 com Optuna/MLflow reais e treino simulado, sem GPU."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import experimento_4x8 as exp

hpo = exp.load_hpo()
try:
    hpo.import_optuna()
    import mlflow  # noqa: F401
    AVAILABLE = True
except ImportError:
    AVAILABLE = False


@unittest.skipUnless(AVAILABLE, "Instale requirements-hpo.txt.")
class Experiment4x8Tests(unittest.TestCase):
    def test_two_models_same_search_and_comparison(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as directory:  # SQLite fica aberto no Windows
            root = Path(directory)
            dataset = root / "dataset.xlsx"
            dataset.write_bytes(b"dataset sintetico")
            self.enterContext(patch.object(hpo, "DATASET_PATH", dataset))
            configs = []

            def worker(command, **kwargs):
                config = json.loads(Path(command[-1]).read_text())
                configs.append(config)
                big = config["model_id"].endswith("9B")
                params = config["params"]
                loss = (1.8 if big else 2.0) + abs(params["learning_rate"] - 2.5e-4) * 100
                minutes = params["num_train_epochs"] * (20 if big else 14)
                hpo.write_json(Path(config["output_dir"]) / "result.json", {
                    "final_eval_loss": loss, "training_wall_seconds": minutes * 60,
                    "peak_vram_gib": 11.0 if big else 6.0})
                return SimpleNamespace(returncode=0)

            settings = exp.ExperimentSettings(n_trials=3, output_dir=root / "saida")
            experiment = exp.Experiment4x8(settings, hpo=hpo)
            with patch.object(hpo.subprocess, "run", side_effect=worker):
                experiment.run_studies()
                experiment.run_studies()  # retomar não cria tentativas extras
            summaries = experiment.report()

            self.assertEqual(len(configs), 6)
            by_model = {m: [c for c in configs if c["model_id"] == m] for m in ("unsloth/Qwen3.5-4B", "unsloth/Qwen3.5-9B")}
            self.assertEqual([len(v) for v in by_model.values()], [3, 3])
            # Mesma semente e mesmo espaço: os dois estudos testam os mesmos hiperparâmetros.
            self.assertEqual([c["params"] for c in by_model["unsloth/Qwen3.5-4B"]],
                             [c["params"] for c in by_model["unsloth/Qwen3.5-9B"]])
            small, big = summaries
            self.assertEqual((small.completed, big.completed), (3, 3))
            self.assertLess(big.best_loss, small.best_loss)
            self.assertEqual(big.max_peak_vram_gib, 11.0)
            self.assertAlmostEqual(small.minutes_per_epoch, 14.0)
            for name in ("tentativas.csv", "resumo.json", "resumo.md", "historico_otimizacao.html", "perda_vs_tempo.html"):
                self.assertTrue((settings.report_dir / name).is_file(), name)

    def test_dry_run_lists_both_models(self):
        with patch("builtins.print") as printed:
            exp.main(["--dry-run", "--n-trials", "2"])
        plan = json.loads(printed.call_args[0][0])
        self.assertEqual([p["modelo"] for p in plan], ["unsloth/Qwen3.5-4B", "unsloth/Qwen3.5-9B"])
        self.assertIn("--model-id unsloth/Qwen3.5-9B", plan[1]["comando"])


if __name__ == "__main__":
    unittest.main()
