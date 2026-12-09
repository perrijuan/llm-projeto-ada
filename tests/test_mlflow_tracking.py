"""Verify simplified tracking with a real MLflow store and a separate worker."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import mlflow
    from ada_llm.tracking.mlflow_tracking import configure_tracking
    AVAILABLE = True
except ImportError:
    AVAILABLE = False

ROOT = Path(__file__).resolve().parents[1]

WORKER = '''
import json, sys
from pathlib import Path
from types import SimpleNamespace
import mlflow
import ada_llm.tracking.mlflow_tracking as tracking
config = json.loads(Path(sys.argv[1]).read_text())
output = Path(config['output_dir'])
tracking.version = lambda name: 'test-version'
args = SimpleNamespace(to_dict=lambda: {'learning_rate': 0.0001, 'report_to': 'mlflow'})
model = SimpleNamespace(peft_config={'default': SimpleNamespace(to_dict=lambda: {'r': 4, 'targets': {'q', 'v'}})})
trainer = SimpleNamespace(state=SimpleNamespace(global_step=2), model=model)
with tracking.trial_run(config, 9, 1):
    assert mlflow.active_run().info.run_id == config['run_id']
    assert 'MLFLOW_NESTED_RUN' not in __import__('os').environ
    tracking.log_trial_setup(args, model)
    if config.get('fail'):
        raise RuntimeError('simulated training failure')
    metrics = {'final_eval_loss': 0.7, 'training_wall_seconds': 2.0, 'peak_vram_gib': 1.0}
    (output / 'history.json').write_text('[{"eval_loss": 0.7}]')
    (output / 'result.json').write_text(json.dumps(metrics))
    (output / 'adapter').mkdir()
    (output / 'adapter' / 'adapter_config.json').write_text('{}')
    tracking.log_trial_results(metrics, output, trainer, None)
'''


@unittest.skipUnless(AVAILABLE, 'Instale requirements-hpo.txt.')
class TrackingTests(unittest.TestCase):
    def test_worker_reuses_child_run_logs_snapshots_results_and_failures(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            uri, experiment = configure_tracking(output, 'tracking-test')
            client = mlflow.MlflowClient(tracking_uri=uri)
            for fail in (False, True):
                with self.subTest(fail=fail):
                    trial_dir = output / str(fail)
                    trial_dir.mkdir()
                    with mlflow.start_run(run_name='study') as parent:
                        with self.assertRaisesRegex(RuntimeError, 'worker failed') if fail else nullcontext():
                            with mlflow.start_run(run_name='trial', nested=True) as child:
                                config = dict(tracking_uri=uri, run_id=child.info.run_id,
                                              output_dir=str(trial_dir), fail=fail)
                                config_path = trial_dir / 'trial_config.json'
                                config_path.write_text(json.dumps(config))
                                env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
                                           MLFLOW_NESTED_RUN='TRUE', MLFLOW_RUN_ID='wrong-id')
                                worker = subprocess.run([sys.executable, '-c', WORKER, str(config_path)],
                                                        cwd=ROOT, env=env, capture_output=True, text=True)
                                if fail:
                                    self.assertNotEqual(worker.returncode, 0)
                                    raise RuntimeError('worker failed')
                                else:
                                    self.assertEqual(worker.returncode, 0, worker.stderr)
                        run = client.get_run(child.info.run_id)
                        self.assertEqual(run.data.tags['mlflow.parentRunId'], parent.info.run_id)
                        self.assertEqual(run.info.status, 'FAILED' if fail else 'FINISHED')
                        self.assertEqual(run.data.params['train_examples'], '9')
                        files = {f.path for f in client.list_artifacts(child.info.run_id)}
                        self.assertTrue({'trial_config.json', 'sft_config.json', 'lora_config.json', 'versions.json'} <= files)
                        if not fail:
                            self.assertEqual(run.data.metrics['final_eval_loss'], 0.7)
                            self.assertTrue({'history.json', 'result.json', 'adapter'} <= files)
            runs = client.search_runs([experiment.experiment_id])
            self.assertEqual(len(runs), 4)  # Exactly one parent and one child per attempt.

    def test_optional_model_packaging_failure_preserves_results(self):
        from types import SimpleNamespace
        import ada_llm.tracking.mlflow_tracking as tracking
        with TemporaryDirectory() as directory:
            output = Path(directory)
            configure_tracking(output, 'packaging-test')
            (output / 'adapter').mkdir()
            for name in ('history.json', 'result.json'):
                (output / name).write_text('{}')
            trainer = SimpleNamespace(state=SimpleNamespace(global_step=1), model=object())
            with mlflow.start_run() as run:
                with patch('mlflow.transformers.log_model', side_effect=ValueError('not supported')):
                    tracking.log_trial_results({'final_eval_loss': 0.5}, output, trainer, None, package_model=True)
                saved = mlflow.MlflowClient().get_run(run.info.run_id)
                self.assertEqual(saved.data.metrics['final_eval_loss'], 0.5)
                self.assertEqual(saved.data.tags['transformers_model_packaging_error'], 'not supported')


if __name__ == '__main__':
    unittest.main()
