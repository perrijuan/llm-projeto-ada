"""Testes do baseline com dataset escolhido, sem GPU."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import unittest.mock

from openpyxl import Workbook

import ada_llm.training.finetune_baseline as fb


def write_xlsx(path: Path, rows):
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["question", "answer"])
    for row in rows:
        sheet.append(row)
    workbook.save(path)


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.dataset = Path(self.tmp.name) / "dados.xlsx"
        write_xlsx(self.dataset, [("q1", "a1"), ("q2", "a2"), ("", "vazio")])

    def tearDown(self):
        self.tmp.cleanup()

    def test_output_goes_to_saida_with_the_chosen_name(self):
        config, _ = fb.parse_config(["--dataset", str(self.dataset), "--nome", "baseline-multiclinsum"])
        self.assertEqual(config.output_dir, fb.SAIDA / "baseline-multiclinsum")

    def test_defaults_match_train_py(self):
        config, _ = fb.parse_config(["--dataset", str(self.dataset), "--nome", "b"])
        kwargs = config.sft_kwargs()
        self.assertEqual((kwargs["num_train_epochs"], kwargs["learning_rate"], kwargs["warmup_ratio"],
                          kwargs["lr_scheduler_type"], kwargs["weight_decay"]), (3, 2e-4, 0.05, "linear", 0.0))
        self.assertEqual(kwargs["seed"], kwargs["data_seed"])
        self.assertFalse(kwargs["disable_tqdm"])

    def test_rejects_name_with_path(self):
        with self.assertRaises(SystemExit):
            with unittest.mock.patch("sys.stderr", io.StringIO()):
                fb.parse_config(["--dataset", str(self.dataset), "--nome", "../fora"])

    def test_rejects_missing_dataset(self):
        with self.assertRaises(SystemExit):
            with unittest.mock.patch("sys.stderr", io.StringIO()):
                fb.parse_config(["--dataset", str(Path(self.tmp.name) / "nao.xlsx"), "--nome", "b"])

    def test_dry_run_counts_valid_pairs(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            fb.main(["--dataset", str(self.dataset), "--nome", "b", "--dry-run"])
        self.assertEqual(json.loads(buffer.getvalue())["exemplos_validos"], 2)


class TokenLengthTests(unittest.TestCase):
    def test_counts_examples_above_max_length(self):
        tokenizer = lambda text, add_special_tokens=False: {"input_ids": text.split()}
        rows = [{"text": "a b"}, {"text": "a b c d e"}]
        stats = fb.token_lengths(rows, tokenizer, max_length=3)
        self.assertEqual((stats["exemplos"], stats["truncados"], stats["maximo"]), (2, 1, 5))


if __name__ == "__main__":
    unittest.main()
