#!/usr/bin/env python3
"""Baseline de fine-tuning QLoRA com hiperparâmetros padrão e dataset escolhido.

Usa os mesmos hiperparâmetros do train.py (3 épocas, lr 2e-4, warmup 0,05,
scheduler linear, weight decay 0) para servir de referência antes do Optuna.

Uso:
    python finetune_baseline.py --dataset dataset/outro.xlsx --nome baseline-outro --dry-run
    python finetune_baseline.py --dataset dataset/outro.xlsx --nome baseline-outro
    python finetune_baseline.py --dataset dataset/outro.xlsx --nome baseline-4b --model-id unsloth/Qwen3.5-4B

O dataset segue a estrutura do projeto: .xlsx com as colunas `question` e
`answer` na primeira aba. Tudo é gravado em saida/<nome>/ (adapter, tokenizer,
seed.txt, métricas, comparisons.json, token_lengths.json e benchmarks/).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
SAIDA = ROOT / "saida"
NOME_VALIDO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass(frozen=True)
class BaselineConfig:
    """Hiperparâmetros padrão = os do train.py."""
    dataset: Path
    nome: str
    model_id: str = "unsloth/Qwen3.5-9B"
    epochs: int = 3
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.05
    lr_scheduler_type: str = "linear"
    weight_decay: float = 0.0
    max_length: int = 768
    eval_ratio: float = 0.10
    seed: int = 42
    preview_count: int = 3
    min_free_vram_gib: float = 12.0

    @property
    def output_dir(self) -> Path:
        return SAIDA / self.nome

    def sft_kwargs(self) -> dict:
        return dict(
            output_dir=str(self.output_dir), dataset_text_field="text", max_length=self.max_length,
            per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=4,
            num_train_epochs=self.epochs, learning_rate=self.learning_rate, warmup_ratio=self.warmup_ratio,
            lr_scheduler_type=self.lr_scheduler_type, weight_decay=self.weight_decay,
            logging_steps=5, eval_strategy="epoch", save_strategy="no", optim="adamw_8bit",
            bf16=True, fp16=False, packing=False, gradient_checkpointing=True,
            report_to="none", seed=self.seed, data_seed=self.seed, dataset_num_proc=1,
            disable_tqdm=False,
        )


def token_lengths(dataset, tokenizer, max_length: int) -> dict:
    """Conta tokens de cada exemplo formatado; acima de max_length o SFT corta o fim (a resposta)."""
    from tqdm.auto import tqdm

    lengths = [len(tokenizer(row["text"], add_special_tokens=False)["input_ids"])
               for row in tqdm(dataset, desc="Contando tokens", unit="exemplo")]
    truncated = sum(length > max_length for length in lengths)
    ordered = sorted(lengths)
    return {
        "max_length": max_length, "exemplos": len(lengths), "truncados": truncated,
        "fracao_truncada": truncated / len(lengths) if lengths else 0.0,
        "mediana": ordered[len(ordered) // 2] if ordered else None,
        "maximo": ordered[-1] if ordered else None,
    }


def previews_with_progress(generate_previews, model, tokenizer, examples, desc: str) -> list[dict]:
    from tqdm.auto import tqdm

    results = []
    for example in tqdm(examples, desc=desc, unit="resposta"):
        results.extend(generate_previews(model, tokenizer, [example]))
    return results


def run(config: BaselineConfig, bench) -> dict:
    from finetune_9b import GpuGuard, PreviewWriter

    with bench.phase("runtime_imports"):
        from qwen_core import FastLanguageModel, generate_previews, load_model  # Unsloth primeiro
        from transformers import set_seed
        from trl import SFTConfig, SFTTrainer
        from benchmark import instrument_trainer
        from data_clean import format_dataset, load_data

    GpuGuard(config.min_free_vram_gib).check()
    out = config.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "seed.txt").write_text(str(config.seed), encoding="utf-8")
    (out / "baseline_config.json").write_text(
        json.dumps(asdict(config) | {"output_dir": str(out)}, default=str, ensure_ascii=False, indent=2),
        encoding="utf-8")
    bench.metadata.update(model_id=config.model_id, max_length=config.max_length, seed=config.seed,
                          dataset=str(config.dataset), step_unit="training microbatch")
    set_seed(config.seed)

    with bench.phase("dataset_loading"):
        train_data, eval_data = load_data(config.dataset, config.eval_ratio, config.seed)
        print(f"Exemplos: {len(train_data)} para treino, {len(eval_data)} para avaliação.")
    with bench.phase("model_loading"):
        model, tokenizer = load_model(config.model_id, config.max_length, config.seed)
    previews = eval_data.select(range(min(config.preview_count, len(eval_data))))
    with bench.phase("baseline_previews"):
        before = previews_with_progress(generate_previews, model, tokenizer, previews, "Prévias antes")

    with bench.phase("trainer_setup_and_tokenization"):
        FastLanguageModel.for_training(model)
        train_text = format_dataset(train_data, tokenizer)
        eval_text = format_dataset(eval_data, tokenizer)
        lengths = {"treino": token_lengths(train_text, tokenizer, config.max_length),
                   "validacao": token_lengths(eval_text, tokenizer, config.max_length)}
        (out / "token_lengths.json").write_text(json.dumps(lengths, ensure_ascii=False, indent=2), encoding="utf-8")
        if lengths["treino"]["truncados"]:
            print(f"Aviso: {lengths['treino']['truncados']} de {lengths['treino']['exemplos']} exemplos de treino "
                  f"passam de {config.max_length} tokens e perdem o fim da resposta. Considere --max-length maior.")
        trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=train_text,
                             eval_dataset=eval_text, args=SFTConfig(**config.sft_kwargs()))
        model.print_trainable_parameters()
    instrument_trainer(trainer, bench)
    with bench.phase("trainer_train_total"):
        result = trainer.train()
    with bench.phase("final_model_saving"):
        trainer.save_model(str(out))
        tokenizer.save_pretrained(str(out))
        trainer.save_metrics("train", result.metrics)
        (out / "history.json").write_text(
            json.dumps(trainer.state.log_history, ensure_ascii=False, indent=2), encoding="utf-8")
    # eval_strategy="epoch" já avaliou os pesos finais: usa esse valor em vez de reavaliar.
    final_eval = next((r for r in reversed(trainer.state.log_history) if "eval_loss" in r), {})
    trainer.save_metrics("eval", final_eval)

    with bench.phase("finetuned_previews"):
        after = previews_with_progress(generate_previews, model, tokenizer, previews, "Prévias depois")
    PreviewWriter(out, config.seed).write(before, after)
    print(f"Perda de validação final: {final_eval.get('eval_loss')}")
    print(f"Resultados em {out}")
    return final_eval


def parse_config(argv=None) -> tuple[BaselineConfig, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True, help="Arquivo .xlsx com colunas question e answer.")
    parser.add_argument("--nome", required=True, help="Nome da rodada; grava em saida/<nome>/.")
    d = BaselineConfig(dataset=Path("."), nome="x")
    parser.add_argument("--model-id", default=d.model_id)
    parser.add_argument("--max-length", type=int, default=d.max_length)
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--min-free-vram", type=float, default=d.min_free_vram_gib)
    parser.add_argument("--gpu", help="Índice da GPU (define CUDA_VISIBLE_DEVICES antes de importar o torch).")
    parser.add_argument("--dry-run", action="store_true", help="Confere o dataset e mostra a configuração, sem treinar.")
    args = parser.parse_args(argv)
    if not NOME_VALIDO.match(args.nome):
        parser.error("--nome deve ter só letras, números, ponto, hífen ou sublinhado (sem barras).")
    dataset = args.dataset.expanduser().resolve()
    if dataset.suffix.lower() != ".xlsx" or not dataset.is_file():
        parser.error(f"--dataset deve ser um arquivo .xlsx existente: {dataset}")
    if args.max_length < 1:
        parser.error("--max-length deve ser positivo.")
    config = BaselineConfig(dataset=dataset, nome=args.nome, model_id=args.model_id,
                            max_length=args.max_length, seed=args.seed,
                            min_free_vram_gib=args.min_free_vram)
    return config, args


def main(argv=None) -> None:
    config, args = parse_config(argv)
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu  # precisa vir antes de qualquer import do torch
    if args.dry_run:
        from data_clean import read_examples
        examples = read_examples(config.dataset)
        print(json.dumps(asdict(config) | {"output_dir": str(config.output_dir), "exemplos_validos": len(examples)},
                         default=str, ensure_ascii=False, indent=2))
        return
    if (config.output_dir / "adapter_config.json").exists():
        raise FileExistsError(f"Já existe um adaptador em {config.output_dir}. Escolha outro --nome.")
    from benchmark import benchmark_run
    with benchmark_run("train", config.output_dir) as bench:
        run(config, bench)


if __name__ == "__main__":
    main()
