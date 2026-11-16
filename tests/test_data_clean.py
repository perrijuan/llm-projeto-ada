"""Verifica filtros e consistência dos prompts sem baixar o modelo."""

import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

from llm_ada.dados.data_clean import (
    clean_text,
    format_example,
    load_data,
    make_messages,
)


class DataPreparationTests(unittest.TestCase):
    def test_missing_values_do_not_become_training_text(self):
        for value in (None, 123, "", " \n\t "):
            with self.subTest(value=value):
                self.assertEqual(clean_text(value), "")

    def test_paragraphs_are_preserved(self):
        self.assertEqual(clean_text("  Resposta.\n\nOutro parágrafo. "), "Resposta.\n\nOutro parágrafo.")

    def test_split_uses_all_examples_and_dataset_size(self):
        examples = [{"Question": "Pergunta?", "Answer": "Resposta."}] * 2531
        dataset = Mock()
        dataset.__len__ = Mock(return_value=len(examples))
        dataset.train_test_split.return_value = {"train": "train split", "test": "eval split"}
        dataset_class = Mock()
        dataset_class.from_list.return_value = dataset
        with patch("llm_ada.dados.data_clean.read_examples", return_value=examples), patch.dict(
            "sys.modules", {"datasets": SimpleNamespace(Dataset=dataset_class)}
        ):
            result = load_data("dataset.xlsx", eval_ratio=0.10, seed=42)
        dataset_class.from_list.assert_called_once_with(examples)
        dataset.train_test_split.assert_called_once_with(test_size=253, seed=42)
        self.assertEqual(result, ("train split", "eval split"))

    def test_training_uses_the_same_prompt_as_inference(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = "formatted conversation"
        example = {"Question": "What is COPD?", "Answer": "A chronic lung disease."}

        result = format_example(example, tokenizer)

        self.assertEqual(result, {"text": "formatted conversation"})
        messages = tokenizer.apply_chat_template.call_args.args[0]
        self.assertEqual(messages, [
            {"role": "user", "content": example["Question"]},
            {"role": "assistant", "content": example["Answer"]},
        ])
        self.assertEqual(messages[:-1], make_messages(example["Question"]))
        self.assertEqual(messages[-1], {"role": "assistant", "content": example["Answer"]})
        self.assertFalse(tokenizer.apply_chat_template.call_args.kwargs["enable_thinking"])
        self.assertFalse(tokenizer.apply_chat_template.call_args.kwargs["add_generation_prompt"])

    def test_invalid_split_is_rejected_before_loading_data(self):
        for eval_ratio in (0, 1, -0.1, 1.1):
            with self.subTest(eval_ratio=eval_ratio):
                with self.assertRaisesRegex(ValueError, "eval_ratio"):
                    load_data("unused", eval_ratio=eval_ratio, seed=42)


if __name__ == "__main__":
    unittest.main()
