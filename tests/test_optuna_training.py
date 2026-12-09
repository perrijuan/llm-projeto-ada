"""Testa orquestração com Optuna/MLflow reais e treino simulado, sem GPU."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "ada_llm" / "hpo" / "optuna.py"
spec = importlib.util.spec_from_file_location("ada_hpo_entry", SCRIPT)
hpo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hpo)


try:
    hpo.import_optuna()
    import mlflow
    HPO_AVAILABLE = True
except ImportError:
    HPO_AVAILABLE = False


@unittest.skipUnless(HPO_AVAILABLE, "Instale requirements-hpo.txt para testar a integração.")
class HpoTests(unittest.TestCase):
    def test_import_uses_installed_package_not_local_optuna_file(self):
        package = hpo.import_optuna()
        self.assertNotEqual(Path(package.__file__).resolve(), SCRIPT)
        self.assertTrue(callable(package.create_study))

    def test_training_settings_keep_validation_and_fixed_batch(self):
        params = dict(hpo.BASELINE, logging_steps=5, weight_decay=0.0, lr_scheduler_type="linear")
        config = hpo.training_kwargs(params, "trial", 42)
        self.assertEqual(config["report_to"], "mlflow")
        self.assertEqual(config["per_device_train_batch_size"], 1)
        self.assertEqual(config["gradient_accumulation_steps"], 4)
        self.assertEqual(config["eval_strategy"], "epoch")
        self.assertEqual(config["save_strategy"], "no")
        self.assertEqual(config["seed"], config["data_seed"])

    def test_default_search_does_not_optimize_logging(self):
        trial = hpo.import_optuna().trial.FixedTrial(hpo.BASELINE)
        params = hpo.suggest_params(trial)
        self.assertEqual(params["logging_steps"], 5)
        self.assertNotIn("logging_steps", trial.params)
        extended = dict(hpo.BASELINE, logging_steps=20, weight_decay=0.05, lr_scheduler_type="cosine")
        self.assertEqual(hpo.suggest_params(hpo.import_optuna().trial.FixedTrial(extended), True, True), extended)

    def test_persistent_study_nested_runs_and_failed_trial(self):
        import mlflow
        optuna = hpo.import_optuna()
        with TemporaryDirectory() as directory:
            output = Path(directory)
            dataset = output / "dataset.xlsx"
            dataset.write_bytes(b"synthetic dataset fingerprint for orchestration test")
            self.enterContext(patch.object(hpo, "DATASET_PATH", dataset))
            configs = []

            def worker(command, **kwargs):
                config = json.loads(Path(command[-1]).read_text())
                configs.append(config)
                kwargs["stdout"].write("Treino simulado para testar a orquestração.\n")
                if len(configs) == 2:
                    return SimpleNamespace(returncode=3)
                value = 1.0 + config["params"]["learning_rate"] * 100 + config["params"]["num_train_epochs"] / 10
                hpo.write_json(Path(config["output_dir"]) / "result.json", {"final_eval_loss": value})
                mlflow.MlflowClient(tracking_uri=config["tracking_uri"]).log_metric(config["run_id"], "final_eval_loss", value)
                return SimpleNamespace(returncode=0)

            argv = ["--output-dir", str(output), "--study-name", "test", "--experiment-name", "test-hpo", "--n-trials", "3"]
            with patch.object(hpo.subprocess, "run", side_effect=worker):
                hpo.main(argv)
                hpo.main(argv[:-1] + ["1"])
            study = optuna.load_study(study_name="test", storage=f"sqlite:///{output / 'optuna.db'}")
            self.assertEqual(len(study.trials), 4)
            self.assertEqual(study.trials[1].state, optuna.trial.TrialState.FAIL)
            self.assertEqual(study.trials[0].params, hpo.BASELINE)
            self.assertEqual({config["seed"] for config in configs}, {42})
            self.assertEqual(len({config["output_dir"] for config in configs}), 4)
            best = json.loads((output / "test/best_params.json").read_text())
            self.assertEqual(best["final_eval_loss"], study.best_value)
            for name in ("trials.csv", "history.html", "parallel.html", "slice.html", "param_importances.json"):
                self.assertTrue((output / "test" / name).is_file(), name)
            client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{output / 'mlflow.db'}")
            for trial in study.trials:
                run = client.get_run(trial.user_attrs["mlflow_run_id"])
                self.assertIn("mlflow.parentRunId", run.data.tags)
                self.assertEqual(run.info.status, "FAILED" if trial.number == 1 else "FINISHED")
            with self.assertRaisesRegex(ValueError, "mudaram"):
                hpo.main(argv + ["--seed", "99"])


if __name__ == "__main__":
    unittest.main()
