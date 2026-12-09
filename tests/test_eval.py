"""Verifica a seleção da avaliação sem carregar o modelo ou exigir GPU."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ada_llm.evaluation.eval import generate_responses, load_remaining_examples


class Examples(list):
    def select(self, indices):
        return Examples(self[index] for index in indices)


class EvaluationSelectionTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.model_dir = Path(self.directory.name)
        (self.model_dir / "seed.txt").write_text("42", encoding="utf-8")
        self.examples = Examples(
            {"Question": f"Pergunta {index}", "Answer": f"Resposta {index}"}
            for index in range(5)
        )
        self.comparisons = [
            {"pergunta": row["Question"], "resposta_dataset": row["Answer"], "seed": 42}
            for row in self.examples[:3]
        ]

    def select_examples(self):
        (self.model_dir / "comparisons.json").write_text(
            json.dumps(self.comparisons), encoding="utf-8"
        )
        with patch("ada_llm.evaluation.eval.load_data", return_value=("treino", self.examples)) as load:
            result = load_remaining_examples(Path("dataset.xlsx"), self.model_dir, 0.1)
        load.assert_called_once_with(Path("dataset.xlsx"), 0.1, 42)
        return result

    def test_uses_saved_seed_and_only_remaining_evaluation_examples(self):
        seed, count, remaining = self.select_examples()
        self.assertEqual((seed, count), (42, 3))
        self.assertEqual(remaining, self.examples[3:])

    def test_limits_selection_to_configured_questions_after_previews(self):
        self.examples = Examples(
            {"Question": f"Pergunta {index}", "Answer": f"Resposta {index}"}
            for index in range(325)
        )
        seed, count, selected = self.select_examples()
        self.assertEqual((seed, count), (42, 3))
        self.assertEqual(len(selected), 300)
        self.assertEqual(selected, self.examples[3:303])

    def test_rejects_changed_split_or_reference(self):
        for key, value in (
            ("pergunta", "Outra pergunta"),
            ("resposta_dataset", "Outra resposta"),
            ("seed", 99),
        ):
            with self.subTest(key=key):
                original = self.comparisons[0][key]
                self.comparisons[0][key] = value
                with self.assertRaisesRegex(ValueError, "não correspondem"):
                    self.select_examples()
                self.comparisons[0][key] = original

    def test_no_remaining_examples_when_all_were_previewed(self):
        self.examples = Examples(self.examples[:3])
        self.assertEqual(self.select_examples()[2], [])


class ResponseGenerationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.paths = {
            "results_path": self.root / "comparison.jsonl",
            "csv_path": self.root / "comparison.csv",
            "base_path": self.root / "base.jsonl",
        }
        self.examples = [
            {"Question": 'Pergunta com "aspas", acento e\nparágrafo?', "Answer": "Referência\ncompleta."},
            {"Question": "Outra pergunta?", "Answer": "Outra referência."},
        ]
        self.events = []

    def run_comparison(self, fail_second_round=False):
        def load(model_name):
            self.events.append(("load", model_name))
            if model_name == "adapter":
                # Todas as respostas base devem estar persistidas antes da segunda rodada.
                rows = self.paths["base_path"].read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(rows), len(self.examples))
            return model_name, "tokenizer"

        def generate(model, tokenizer, question, max_new_tokens):
            self.events.append(("generate", model, question, max_new_tokens))
            if model == "adapter" and fail_second_round:
                raise RuntimeError("Falha na segunda rodada")
            # A segunda pergunta retorna o mesmo texto nas duas condições.
            return question if question == "Outra pergunta?" else f"{model}: {question}"

        generate_responses(
            self.examples, 3, 42, "base", Path("adapter"),
            load, generate, lambda: self.events.append(("release",)), **self.paths,
        )

    def test_two_complete_rounds_and_lossless_paired_exports(self):
        self.run_comparison()
        self.assertEqual([e[:2] for e in self.events], [
            ("load", "base"), ("generate", "base"), ("generate", "base"),
            ("release",), ("load", "adapter"), ("generate", "adapter"),
            ("generate", "adapter"), ("release",),
        ])
        generations = [e for e in self.events if e[0] == "generate"]
        self.assertEqual([e[2:] for e in generations[:2]], [e[2:] for e in generations[2:]])
        records = [json.loads(line) for line in self.paths["results_path"].read_text(encoding="utf-8").splitlines()]
        with self.paths["csv_path"].open(encoding="utf-8-sig", newline="") as stream:
            csv_records = list(csv.DictReader(stream))
        self.assertEqual(csv_records, [{k: str(v) for k, v in row.items()} for row in records])
        self.assertEqual([r["indice_avaliacao"] for r in records], [4, 5])
        for record in records:
            self.assertNotIn("resposta_mudou", record)
            self.assertEqual(list(record)[2:4], ["resposta_base", "resposta_qlora"])
        self.assertEqual(records[0]["pergunta"], self.examples[0]["Question"])
        self.assertEqual(records[0]["resposta_dataset"], self.examples[0]["Answer"])
        self.assertEqual(records[0]["resposta_base"], "base: " + self.examples[0]["Question"])
        self.assertEqual(records[0]["resposta_qlora"], "adapter: " + self.examples[0]["Question"])

    def test_preserves_baseline_and_releases_memory_on_second_round_failure(self):
        with self.assertRaisesRegex(RuntimeError, "segunda rodada"):
            self.run_comparison(fail_second_round=True)
        self.assertEqual(len(self.paths["base_path"].read_text().splitlines()), 2)
        self.assertEqual(self.paths["results_path"].read_text(), "")
        self.assertEqual(self.events[-1], ("release",))

    def test_existing_outputs_are_not_overwritten(self):
        for path in self.paths.values():
            with self.subTest(path=path):
                path.write_text("resultado anterior", encoding="utf-8")
                with self.assertRaises(FileExistsError):
                    self.run_comparison()
                self.assertEqual(path.read_text(), "resultado anterior")
                self.assertEqual(self.events, [])
                path.unlink()


if __name__ == "__main__":
    unittest.main()
