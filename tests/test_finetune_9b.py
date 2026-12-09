"""Testes do fine-tuning isolado do 9B, sem GPU."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import ada_llm.training.finetune_9b as ft

GIB = 1024**3


def fake_torch(free_gib, total_gib=16, cuda=True, bf16=True):
    return SimpleNamespace(cuda=SimpleNamespace(
        is_available=lambda: cuda, is_bf16_supported=lambda: bf16,
        mem_get_info=lambda: (free_gib * GIB, total_gib * GIB)))


class GpuGuardTests(unittest.TestCase):
    def test_stops_when_optuna_is_using_the_gpu(self):
        with self.assertRaises(ft.InsufficientVramError):
            ft.GpuGuard(12, fake_torch(free_gib=7)).check()

    def test_passes_with_enough_free_memory(self):
        ft.GpuGuard(12, fake_torch(free_gib=15)).check()

    def test_requires_cuda(self):
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            ft.GpuGuard(12, fake_torch(15, cuda=False)).check()


class ConfigTests(unittest.TestCase):
    def test_defaults_are_9b_with_best_experiment_6_values(self):
        config, _ = ft.parse_config([])
        self.assertEqual(config.model_id, "unsloth/Qwen3.5-9B")
        self.assertEqual(config.output_dir.name, "qwen35-9b-medpt")
        kwargs = config.sft_kwargs(768)
        self.assertEqual((kwargs["num_train_epochs"], kwargs["learning_rate"], kwargs["lr_scheduler_type"]),
                         (2, 2.5e-4, "cosine"))
        self.assertEqual(kwargs["seed"], kwargs["data_seed"])

    def test_cli_overrides(self):
        config, args = ft.parse_config(["--epochs", "3", "--learning-rate", "2e-4", "--gpu", "1"])
        self.assertEqual((config.epochs, config.learning_rate, args.gpu), (3, 2e-4, "1"))


class PreviewWriterTests(unittest.TestCase):
    def test_writes_the_format_eval_py_reads(self):
        with TemporaryDirectory() as directory:
            before = [{"question": "q", "reference": "r", "prediction": "antes"}]
            after = [{"question": "q", "reference": "r", "prediction": "depois"}]
            path = ft.PreviewWriter(Path(directory), 42).write(before, after)
            row = json.loads(path.read_text(encoding="utf-8"))[0]
            self.assertEqual(set(row), {"pergunta", "resposta_inferencia", "resposta_antes_do_fine_tuning",
                                        "resposta_dataset", "seed"})
            self.assertEqual((row["pergunta"], row["resposta_dataset"], row["seed"]), ("q", "r", 42))


if __name__ == "__main__":
    unittest.main()
