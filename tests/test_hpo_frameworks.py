"""Testes do comparador de otimizadores, sem GPU."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import unittest.mock

from openpyxl import Workbook

import ada_llm.hpo.hpo_frameworks as hf


def write_xlsx(path: Path, n: int):
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["question", "answer"])
    for i in range(n):
        sheet.append([f"caso {i}", f"resumo {i}"])
    workbook.save(path)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.dataset = Path(self.tmp.name) / "dados.xlsx"
        write_xlsx(self.dataset, 50)

    def tearDown(self):
        self.tmp.cleanup()

    def args(self, *extra):
        return ["--dataset", str(self.dataset), "--nome", "cmp", *extra]


class SplitTests(Base):
    def test_splits_are_disjoint_fixed_and_sized(self):
        train, val, test = hf.load_splits(self.dataset, 0.1, 0.1, 42)
        self.assertEqual((len(train), len(val), len(test)), (40, 5, 5))
        q = lambda d: {r["Question"] for r in d}
        self.assertFalse(q(train) & q(val) or q(train) & q(test) or q(val) & q(test))
        again = hf.load_splits(self.dataset, 0.1, 0.1, 42)
        self.assertEqual(q(test), q(again[2]))


class ArgsTests(Base):
    def test_defaults(self):
        args = hf.parse_args(self.args())
        self.assertEqual(args.sampler_list, ["random", "tpe", "gp", "hebo"])
        self.assertEqual((args.n_trials, args.pruner), (12, "asha"))

    def test_rejects_unknown_sampler_and_bad_name(self):
        with unittest.mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                hf.parse_args(self.args("--samplers", "tpe,cmaes"))
            with self.assertRaises(SystemExit):
                hf.parse_args(["--dataset", str(self.dataset), "--nome", "../x"])

    def test_dry_run_reports_split(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            hf.main(self.args("--dry-run", "--samplers", "random,tpe"))
        plan = json.loads(buffer.getvalue())
        self.assertEqual(plan["split"], {"treino": 40, "validacao": 5, "teste": 5})
        self.assertEqual(plan["otimizadores"], ["random", "tpe"])
        self.assertEqual(plan["objective"], "maximize val_rouge_l")


class OptimizerTests(unittest.TestCase):
    def setUp(self):
        self.optuna = hf.import_optuna()

    def test_samplers_are_built(self):
        s = self.optuna.samplers
        for name, cls in (("random", s.RandomSampler), ("tpe", s.TPESampler), ("gp", s.GPSampler)):
            self.assertIsInstance(hf.make_sampler(name, self.optuna, 42), cls)

    def test_pruned_trials_and_summary_with_fake_objective(self):
        self.optuna.logging.set_verbosity(self.optuna.logging.WARNING)
        study = self.optuna.create_study(direction="maximize", sampler=hf.make_sampler("random", self.optuna, 0),
                                         pruner=hf.make_pruner("asha", self.optuna))
        study.enqueue_trial(hf.BASELINE)

        def objective(trial):
            params = hf.suggest_params(trial)
            for epoch in range(1, params["num_train_epochs"] + 1):
                loss = params["learning_rate"] * 1000 / epoch
                trial.report(-loss, epoch)
                if trial.should_prune():
                    raise self.optuna.TrialPruned()
            return 1 - params["learning_rate"] * 1000

        study.optimize(objective, n_trials=8)
        summary = hf.summarize_study("random", study, self.optuna, 1.0)
        self.assertEqual(summary["trials"], 8)
        self.assertEqual(summary["completos"] + summary["podados"], 8)
        self.assertEqual(len(summary["curva_melhor_rouge_l"]), 8)
        self.assertEqual(study.trials[0].params["learning_rate"], hf.BASELINE["learning_rate"])
        with TemporaryDirectory() as directory:
            paths = hf.write_comparison([summary], Path(directory))
            self.assertTrue(all(p.exists() for p in paths))


if __name__ == "__main__":
    unittest.main()
