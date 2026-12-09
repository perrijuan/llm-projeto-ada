#!/usr/bin/env python3
"""Fine-tuning isolado do Qwen3.5 9B (QLoRA), separado da busca do Optuna.

Uso:
    python -m ada_llm.training.finetune_9b --dry-run                 # mostra a configuração e a VRAM livre
    python -m ada_llm.training.finetune_9b                           # treina com os melhores valores do Experimento 6
    python -m ada_llm.training.finetune_9b --epochs 3 --learning-rate 2e-4
    python -m ada_llm.training.finetune_9b --gpu 1                   # usa a segunda GPU, se existir

Grava em saida/qwen35-9b-medpt/ os mesmos arquivos que o train.py grava para o 4B
(adapter, tokenizer, seed.txt, métricas, comparisons.json e benchmarks/).
Assim, o eval.py pode avaliar o 9B depois:

    python -m ada_llm.evaluation.eval --modelo-dir saida/qwen35-9b-medpt

Mesma GPU que o Optuna: os dois processos dividem a VRAM. Antes de carregar o
modelo, o script confere a memória livre e para se não houver o suficiente, para
não derrubar a busca que já está rodando.

    FineTuneConfig  ─┐
    GpuGuard        ─┼─> FineTuner.run() ──> PreviewWriter
    (benchmark.py)  ─┘
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path

from ada_llm.paths import PROJECT_ROOT

ROOT = PROJECT_ROOT


# ======================================================================
# Configuração
# ======================================================================

@dataclass(frozen=True)
class FineTuneConfig:
    """Hiperparâmetros padrão = melhor tentativa do Experimento 6 (2 épocas, lr 2,5e-4, cosine)."""
    model_id: str = "unsloth/Qwen3.5-9B"
    output_dir: Path = ROOT / "saida" / "qwen35-9b-medpt"
    epochs: int = 2
    learning_rate: float = 2.5e-4
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    weight_decay: float = 0.0
    seed: int = 42
    preview_count: int = 3
    min_free_vram_gib: float = 12.0  # estimativa para 9B em 4 bits + LoRA + ativações (contexto 768)

    def sft_kwargs(self, max_length: int) -> dict:
        from ada_llm.models.precision import precision_kwargs

        return dict(
            output_dir=str(self.output_dir), dataset_text_field="text", max_length=max_length,
            per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=4,
            num_train_epochs=self.epochs, learning_rate=self.learning_rate, warmup_ratio=self.warmup_ratio,
            lr_scheduler_type=self.lr_scheduler_type, weight_decay=self.weight_decay,
            logging_steps=5, eval_strategy="epoch", save_strategy="no", optim="adamw_8bit",
            **precision_kwargs(), packing=False, gradient_checkpointing=True,
            report_to="none", seed=self.seed, data_seed=self.seed, dataset_num_proc=1,
        )


# ======================================================================
# Verificação da GPU
# ======================================================================

class InsufficientVramError(RuntimeError):
    """Não há VRAM livre suficiente (provavelmente o Optuna está usando a GPU)."""


class GpuGuard:
    """Confere CUDA e memória livre antes de carregar o modelo."""

    def __init__(self, min_free_gib: float, torch_module=None):
        self.min_free_gib = min_free_gib
        self._torch = torch_module

    @property
    def torch(self):
        if self._torch is None:
            import torch
            self._torch = torch
        return self._torch

    def free_and_total_gib(self) -> tuple[float, float]:
        free, total = self.torch.cuda.mem_get_info()
        return free / 1024**3, total / 1024**3

    def check(self) -> None:
        if not self.torch.cuda.is_available():
            raise RuntimeError("Este treino requer uma GPU NVIDIA com CUDA.")
        free, total = self.free_and_total_gib()
        print(f"VRAM livre: {free:.1f} de {total:.1f} GiB (mínimo pedido: {self.min_free_gib:.1f} GiB).")
        if free < self.min_free_gib:
            raise InsufficientVramError(
                f"Só há {free:.1f} GiB livres. Outro processo (o Optuna?) está usando a GPU. "
                "Espere a busca terminar, use --gpu para outra placa ou, por sua conta e risco, "
                "reduza --min-free-vram.")


# ======================================================================
# Prévias antes/depois (mesmo formato do train.py, lido pelo eval.py)
# ======================================================================

class PreviewWriter:
    def __init__(self, output_dir: Path, seed: int):
        self.output_dir = output_dir
        self.seed = seed

    def write(self, before: list[dict], after: list[dict]) -> Path:
        comparisons, blocks = [], []
        for idx, (b, a) in enumerate(zip(before, after, strict=True), start=1):
            comparisons.append({"pergunta": b["question"], "resposta_inferencia": a["prediction"],
                                "resposta_antes_do_fine_tuning": b["prediction"],
                                "resposta_dataset": b["reference"], "seed": self.seed})
            blocks.append(f"{'=' * 80}\nExemplo {idx}\n{'=' * 80}\nSeed: {self.seed}\n"
                          f"Pergunta: {b['question']}\n\nAntes do fine-tuning:\n{b['prediction']}\n\n"
                          f"Depois do fine-tuning (inferência):\n{a['prediction']}\n\n"
                          f"Resposta do dataset:\n{b['reference']}")
        path = self.output_dir / "comparisons.json"
        path.write_text(json.dumps(comparisons, ensure_ascii=False, indent=2), encoding="utf-8")
        (self.output_dir / "comparisons.txt").write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
        return path


# ======================================================================
# Fine-tuning
# ======================================================================

class FineTuner:
    def __init__(self, config: FineTuneConfig, guard: GpuGuard):
        self.config = config
        self.guard = guard

    def run(self, bench) -> dict:
        cfg = self.config
        with bench.phase("runtime_imports"):
            from ada_llm.models.qwen_core import FastLanguageModel, generate_previews, load_model  # Unsloth primeiro
            from transformers import set_seed
            from trl import SFTConfig, SFTTrainer
            from ada_llm.evaluation.benchmark import instrument_trainer
            from ada_llm.data.data_clean import format_dataset, load_data
            from ada_llm.training.train import DATASET_PATH, EVAL_RATIO, MAX_LENGTH

        self.guard.check()  # antes de alocar qualquer coisa na GPU
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        (cfg.output_dir / "seed.txt").write_text(str(cfg.seed), encoding="utf-8")
        (cfg.output_dir / "finetune_config.json").write_text(
            json.dumps(asdict(cfg), default=str, ensure_ascii=False, indent=2), encoding="utf-8")
        bench.metadata.update(model_id=cfg.model_id, max_length=MAX_LENGTH, seed=cfg.seed,
                              step_unit="training microbatch")
        set_seed(cfg.seed)

        with bench.phase("dataset_loading"):
            train_data, eval_data = load_data(DATASET_PATH, EVAL_RATIO, cfg.seed)
            print(f"Exemplos: {len(train_data)} para treino, {len(eval_data)} para avaliação.")
        with bench.phase("model_loading"):
            model, tokenizer = load_model(cfg.model_id, MAX_LENGTH, cfg.seed)
        previews = eval_data.select(range(min(cfg.preview_count, len(eval_data))))
        with bench.phase("baseline_previews"):
            before = generate_previews(model, tokenizer, previews)

        with bench.phase("trainer_setup_and_tokenization"):
            FastLanguageModel.for_training(model)
            trainer = SFTTrainer(model=model, processing_class=tokenizer,
                                 train_dataset=format_dataset(train_data, tokenizer),
                                 eval_dataset=format_dataset(eval_data, tokenizer),
                                 args=SFTConfig(**cfg.sft_kwargs(MAX_LENGTH)))
            model.print_trainable_parameters()
        instrument_trainer(trainer, bench)
        with bench.phase("trainer_train_total"):
            result = trainer.train()
        with bench.phase("final_model_saving"):
            trainer.save_model(str(cfg.output_dir))
            tokenizer.save_pretrained(str(cfg.output_dir))
            trainer.save_metrics("train", result.metrics)
            (cfg.output_dir / "history.json").write_text(
                json.dumps(trainer.state.log_history, ensure_ascii=False, indent=2), encoding="utf-8")
        # eval_strategy="epoch" já avaliou os pesos finais: usa esse valor em vez de reavaliar.
        final_eval = next((r for r in reversed(trainer.state.log_history) if "eval_loss" in r), {})
        trainer.save_metrics("eval", final_eval)

        with bench.phase("finetuned_previews"):
            after = generate_previews(model, tokenizer, previews)
        PreviewWriter(cfg.output_dir, cfg.seed).write(before, after)
        print(f"Perda de validação final: {final_eval.get('eval_loss')}")
        print(f"Adaptador, métricas e comparações salvos em {cfg.output_dir}")
        return final_eval


# ======================================================================
# CLI
# ======================================================================

def parse_config(argv=None) -> tuple[FineTuneConfig, argparse.Namespace]:
    d = FineTuneConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", default=d.model_id)
    parser.add_argument("--output-dir", type=Path, default=d.output_dir)
    parser.add_argument("--epochs", type=int, default=d.epochs)
    parser.add_argument("--learning-rate", type=float, default=d.learning_rate)
    parser.add_argument("--warmup-ratio", type=float, default=d.warmup_ratio)
    parser.add_argument("--lr-scheduler-type", default=d.lr_scheduler_type, choices=["linear", "cosine"])
    parser.add_argument("--weight-decay", type=float, default=d.weight_decay)
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--min-free-vram", type=float, default=d.min_free_vram_gib,
                        help="GiB livres exigidos antes de carregar o modelo.")
    parser.add_argument("--gpu", help="Índice da GPU (define CUDA_VISIBLE_DEVICES antes de importar o torch).")
    parser.add_argument("--dry-run", action="store_true", help="Mostra a configuração e a VRAM livre, sem treinar.")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.learning_rate <= 0:
        parser.error("epochs deve ser positivo e learning-rate maior que zero.")
    config = FineTuneConfig(
        model_id=args.model_id, output_dir=args.output_dir.resolve(), epochs=args.epochs,
        learning_rate=args.learning_rate, warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type, weight_decay=args.weight_decay,
        seed=args.seed, min_free_vram_gib=args.min_free_vram,
    )
    return config, args


def main(argv=None) -> None:
    config, args = parse_config(argv)
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu  # precisa vir antes de qualquer import do torch
    guard = GpuGuard(config.min_free_vram_gib)
    if args.dry_run:
        print(json.dumps(asdict(config), default=str, ensure_ascii=False, indent=2))
        try:
            free, total = guard.free_and_total_gib()
            print(f"VRAM livre agora: {free:.1f} de {total:.1f} GiB.")
        except Exception as error:  # sem torch/CUDA na máquina do dry-run
            print(f"Não foi possível consultar a GPU: {error}")
        return
    if (config.output_dir / "adapter_config.json").exists():
        raise FileExistsError(f"Já existe um adaptador em {config.output_dir}. Use outro --output-dir.")
    from ada_llm.evaluation.benchmark import benchmark_run
    with benchmark_run("train", config.output_dir) as bench:
        FineTuner(config, guard).run(bench)


if __name__ == "__main__":
    main()
