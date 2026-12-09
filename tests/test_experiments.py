"""Real Optuna/MLflow study orchestration with simulated GPU workers."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import ada_llm.experiments.run_experiments as run_experiments

hpo = run_experiments.load_hpo()
try:
    optuna = hpo.import_optuna()
    import mlflow
    AVAILABLE = True
except ImportError:
    AVAILABLE = False


@unittest.skipUnless(AVAILABLE, 'Instale requirements-hpo.txt.')
class ExperimentTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        dataset = Path(directory.name) / 'dataset.xlsx'
        dataset.write_bytes(b'synthetic dataset fingerprint for orchestration test')
        self.enterContext(patch.object(hpo, 'DATASET_PATH', dataset))
        self.enterContext(patch('ada_llm.experiments.run_experiments.load_hpo', return_value=hpo))

    def test_total_budget_resume_failures_and_best_completed_trial(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            attempts = []
            scores = {0: 0.8, 2: 1.2, 3: 0.4, 4: 0.9}
            def worker(command, **kwargs):
                config = json.loads(Path(command[-1]).read_text())
                number = int(Path(config['output_dir']).name.split('_')[-1])
                attempts.append(number)
                kwargs['stdout'].write('Simulated training\n')
                if number == 1:
                    return SimpleNamespace(returncode=3)
                (Path(config['output_dir']) / 'adapter').mkdir()
                hpo.write_json(Path(config['output_dir']) / 'result.json', {'final_eval_loss': scores[number]})
                return SimpleNamespace(returncode=0)
            argv = ['--experiments', '3', '--output-dir', str(root), '--study-name', 'bounded']
            with patch('ada_llm.experiments.run_experiments.load_hpo', return_value=hpo), \
                 patch.object(hpo.subprocess, 'run', side_effect=worker):
                run_experiments.main(argv)
                self.assertEqual(attempts, [0, 1, 2])
                winner_path = root / 'bounded' / 'best_trial.json'
                winner = json.loads(winner_path.read_text())
                self.assertEqual(winner['trial'], 0)  # Not the last trial.
                self.assertEqual(winner['params']['logging_steps'], 5)
                self.assertEqual(winner['params']['weight_decay'], 0.0)
                self.assertTrue(Path(winner['adapter_dir']).is_dir())
                run_experiments.main(argv)  # Reaching the cap must not retrain.
                self.assertEqual(attempts, [0, 1, 2])
                run_experiments.main(['--experiments', '5'] + argv[2:])
                self.assertEqual(attempts, [0, 1, 2, 3, 4])
                winner = json.loads(winner_path.read_text())
                self.assertEqual(winner['trial'], 3)
                self.assertEqual(winner['final_eval_loss'], 0.4)
                run_experiments.main(['--experiments', '2'] + argv[2:])
                self.assertEqual(attempts, [0, 1, 2, 3, 4])
            study = optuna.load_study(study_name='bounded', storage=f'sqlite:///{root / "optuna.db"}')
            self.assertEqual(len(study.trials), 5)
            self.assertEqual(study.best_trial.number, 3)
            self.assertEqual(study.trials[1].state, optuna.trial.TrialState.FAIL)

    def test_waiting_trial_does_not_consume_an_attempt(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            study = optuna.create_study(study_name='queued', storage=f'sqlite:///{root / "optuna.db"}')
            study.enqueue_trial(hpo.BASELINE)
            calls = []
            def worker(command, **kwargs):
                config = json.loads(Path(command[-1]).read_text())
                calls.append(config)
                hpo.write_json(Path(config['output_dir']) / 'result.json', {'final_eval_loss': 1.0})
                return SimpleNamespace(returncode=0)
            with patch('ada_llm.experiments.run_experiments.load_hpo', return_value=hpo), \
                 patch.object(hpo.subprocess, 'run', side_effect=worker):
                run_experiments.main(['--experiments', '1', '--study-name', 'queued', '--output-dir', str(root)])
            self.assertEqual(len(calls), 1)
            self.assertTrue((root / 'queued' / 'best_trial.json').is_file())

    def test_all_failures_have_no_best_trial_and_stop_at_budget(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch('ada_llm.experiments.run_experiments.load_hpo', return_value=hpo), \
                 patch.object(hpo.subprocess, 'run', return_value=SimpleNamespace(returncode=1)) as worker:
                with self.assertRaises(SystemExit) as error:
                    run_experiments.main(['--experiments', '2', '--study-name', 'failed', '--output-dir', str(root)])
                self.assertEqual(error.exception.code, 1)
            self.assertEqual(worker.call_count, 2)
            self.assertFalse((root / 'failed' / 'best_trial.json').exists())
            self.assertTrue((root / 'failed' / 'trials.csv').is_file())


class ExperimentCliTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        dataset = Path(directory.name) / 'dataset.xlsx'
        dataset.write_bytes(b'synthetic dataset fingerprint for orchestration test')
        self.enterContext(patch.object(hpo, 'DATASET_PATH', dataset))
        self.enterContext(patch('ada_llm.experiments.run_experiments.load_hpo', return_value=hpo))

    def test_invalid_budget(self):
        for argv in (['--experiments', '0'], ['--experiments', '-1']):
            with self.subTest(argv=argv), self.assertRaises(SystemExit) as error:
                run_experiments.main(argv)
            self.assertEqual(error.exception.code, 2)

    def test_dry_run_creates_no_study(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / 'not_created'
            run_experiments.main(['--experiments', '7', '--output-dir', str(root), '--dry-run'])
            self.assertFalse(root.exists())


if __name__ == '__main__':
    unittest.main()
