"""Benchmark integration checks without model downloads or GPU training."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from ada_llm.evaluation.benchmark import Benchmark, benchmark_run, instrument_trainer, load_runs, stats
from ada_llm.evaluation.eval import generate_responses


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_nested_phases_completed_counts_and_failed_run(self):
        path = self.root / 'run.json'
        with self.assertRaisesRegex(ValueError, 'failure'):
            with Benchmark('train', path) as bench:
                with bench.step(samples=2, tokens=8):
                    with bench.phase('forward'):
                        pass
                with bench.step(samples=2):
                    with bench.phase('forward'):
                        raise ValueError('failure')
        data = json.loads(path.read_text())
        self.assertEqual(data['status'], 'failed')
        self.assertEqual(data['throughput']['completed_steps'], 1)
        self.assertEqual(data['throughput']['samples'], 2)
        self.assertEqual(data['throughput']['tokens'], 8)
        self.assertEqual(data['timing']['phases']['forward']['count'], 2)
        self.assertIsNone(stats([])['mean_ms'])
        self.assertAlmostEqual(stats([1, 2, 3, 4])['p95_ms'], 3.85)

    def test_trainer_wrappers_preserve_values_and_measure_automatic_eval_save(self):
        trainer = SimpleNamespace(
            training_step=lambda value: value * 2,
            prediction_step=lambda value: (None, value, None),
            evaluate=lambda: {'eval_loss': 1.0},
            _save_checkpoint=lambda value: value,
        )
        with Benchmark('train', self.root / 'train.json') as bench:
            instrument_trainer(trainer, bench)
            self.assertEqual(trainer.training_step(3), 6)
            self.assertEqual(trainer.prediction_step(3), (None, 3, None))
            self.assertEqual(trainer.evaluate(), {'eval_loss': 1.0})
            self.assertEqual(trainer._save_checkpoint('checkpoint'), 'checkpoint')
        data = json.loads((self.root / 'train.json').read_text())
        self.assertEqual(data['throughput']['completed_steps'], 1)
        self.assertEqual(set(data['timing']['phases']), {
            'train_forward_backward', 'eval_forward', 'trainer_evaluation', 'checkpoint_saving'})

    def test_eval_measures_both_rounds_and_keeps_failed_baseline(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                directory = self.root / str(fail)
                directory.mkdir()
                def answer(model, tokenizer, question, max_new_tokens):
                    if fail and model == 'adapter':
                        raise RuntimeError('generation failure')
                    return 'answer'
                def run():
                    with Benchmark('eval', directory / 'eval.json') as bench:
                        generate_responses(
                            [{'Question': 'q', 'Answer': 'a'}], 3, 42, 'base', Path('adapter'),
                            lambda name: (name, 'tokenizer'), answer, lambda: None,
                            results_path=directory / 'paired.jsonl', csv_path=directory / 'paired.csv',
                            base_path=directory / 'base.jsonl', benchmark=bench,
                        )
                if fail:
                    with self.assertRaisesRegex(RuntimeError, 'generation failure'):
                        run()
                else:
                    run()
                data = json.loads((directory / 'eval.json').read_text())
                self.assertEqual(data['throughput']['samples'], 1 if fail else 2)
                self.assertEqual(data['timing']['phases']['base_generation']['count'], 1)
                self.assertEqual(data['timing']['phases']['qlora_generation']['count'], 1)
                self.assertEqual(len((directory / 'base.jsonl').read_text().splitlines()), 1)

    def test_train_entrypoint_uses_real_benchmark_with_mocked_model(self):
        import ada_llm.training.train as train
        class Dataset(list):
            def select(self, indices):
                return Dataset(self[i] for i in indices)
        class Trainer:
            def __init__(self, **kwargs):
                pass
            def training_step(self, value):
                return value
            def prediction_step(self, value):
                return value
            def evaluate(self):
                self.prediction_step(1)
                return {'eval_loss': 1.0}
            def _save_checkpoint(self):
                pass
            def train(self):
                self.training_step(1)
                self.evaluate()
                self._save_checkpoint()
                return SimpleNamespace(metrics={'train_loss': 1.0})
            def save_model(self, path):
                pass
            def save_metrics(self, split, metrics):
                pass
        core, transformers, trl = ModuleType('ada_llm.models.qwen_core'), ModuleType('transformers'), ModuleType('trl')
        core.FastLanguageModel = SimpleNamespace(for_training=lambda model: None)
        core.load_model = lambda *args: (
            SimpleNamespace(print_trainable_parameters=lambda: None),
            SimpleNamespace(save_pretrained=lambda path: None),
        )
        core.generate_previews = lambda model, tokenizer, examples: [
            {'question': 'q', 'prediction': 'p', 'reference': 'a'} for _ in examples]
        transformers.set_seed = lambda seed: None
        trl.SFTConfig = lambda **kwargs: kwargs
        trl.SFTTrainer = Trainer
        with patch.dict('sys.modules', {'ada_llm.models.qwen_core': core, 'transformers': transformers, 'trl': trl}), \
             patch.object(train, 'OUTPUT_DIR', self.root), \
             patch('ada_llm.data.data_clean.load_data', return_value=(Dataset([1]), Dataset([1]))), \
             patch('ada_llm.data.data_clean.format_dataset', side_effect=lambda data, tokenizer: data):
            train.main()
        runs = load_runs(self.root / 'benchmarks')
        self.assertEqual(len(runs), 1)
        run = runs[0]
        self.assertEqual(run['status'], 'completed')
        self.assertEqual(run['throughput']['completed_steps'], 1)
        self.assertEqual(run['timing']['phases']['trainer_evaluation']['count'], 2)
        self.assertEqual(run['timing']['phases']['checkpoint_saving']['count'], 1)
        self.assertEqual(run['metadata']['step_unit'], 'training microbatch')
        self.assertTrue((self.root / 'comparisons.json').is_file())

    def test_unique_runs_reports_and_plots(self):
        import importlib.util
        matplotlib_available = importlib.util.find_spec('matplotlib') is not None
        for _ in range(2):
            with benchmark_run('eval', self.root) as bench:
                with bench.step(samples=1), bench.phase('generation'):
                    pass
        runs = load_runs(self.root / 'benchmarks')
        self.assertEqual(len(runs), 2)
        self.assertEqual(len({d['_stem'] for d in runs}), 2)
        self.assertEqual(len(list(self.root.rglob('report.txt'))), 2)
        if matplotlib_available:
            images = list(self.root.rglob('*.png'))
            self.assertEqual(len(images), 6)
            for image in images:
                self.assertTrue(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))

    def test_report_failure_does_not_hide_original_error(self):
        with patch('ada_llm.evaluation.benchmark.render_run', side_effect=RuntimeError('report error')):
            with self.assertRaisesRegex(ValueError, 'original error'):
                with benchmark_run('train', self.root):
                    raise ValueError('original error')
        self.assertEqual(load_runs(self.root / 'benchmarks')[0]['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
