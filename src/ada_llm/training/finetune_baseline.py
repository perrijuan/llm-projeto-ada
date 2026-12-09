#!/usr/bin/env python3
"""Baseline de fine-tuning QLoRA com hiperparâmetros padrão e dataset escolhido.

Usa os mesmos hiperparâmetros do train.py (3 épocas, lr 2e-4, warmup 0,05,
scheduler linear, weight decay 0) para servir de referência antes do Optuna.

Uso:
    python -m ada_llm.training.finetune_baseline --dataset dataset/outro.xlsx --nome baseline-outro --dry-run
    python -m ada_llm.training.finetune_baseline --dataset dataset/outro.xlsx --nome baseline-outro
    python -m ada_llm.training.finetune_baseline --dataset dataset/outro.xlsx --nome baseline-4b --model-id unsloth/Qwen3.5-4B

O dataset segue a estrutura do projeto: .xlsx com as colunas `question` e
`answer` na primeira aba. Tudo é gravado em saida/<nome>/ (adapter, tokenizer,
seed.txt, métricas, comparisons.json, token_lengths.json e benchmarks/).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re

from ada_llm.paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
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
    experiment_name: str = "ada-baseline"
    tracking_uri: str | None = None

    @property
    def output_dir(self) -> Path:
        return SAIDA / self.nome

    def sft_kwargs(self) -> dict:
        from ada_llm.models.precision import precision_kwargs

        return dict(
            output_dir=str(self.output_dir), dataset_text_field="text", max_length=self.max_length,
            per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=4,
            num_train_epochs=self.epochs, learning_rate=self.learning_rate, warmup_ratio=self.warmup_ratio,
            lr_scheduler_type=self.lr_scheduler_type, weight_decay=self.weight_decay,
            logging_steps=5, eval_strategy="epoch", save_strategy="steps", save_steps=50,
            save_total_limit=2, optim="adamw_8bit",
            **precision_kwargs(), packing=False, gradient_checkpointing=True,
            report_to="mlflow", seed=self.seed, data_seed=self.seed, dataset_num_proc=1,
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


def checkpoint_usable(path: Path) -> bool:
    required = ("adapter_model.safetensors", "optimizer.pt", "rng_state.pth", "scheduler.pt",
                "trainer_state.json", "training_args.bin")
    if any(not (path / name).is_file() or (path / name).stat().st_size == 0 for name in required):
        return False
    import struct
    try:
        json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
        with (path / "adapter_model.safetensors").open("rb") as stream:
            header_size = struct.unpack("<Q", stream.read(8))[0]
            header = stream.read(header_size)
        return len(header) == header_size and bool(json.loads(header))
    except (OSError, ValueError, json.JSONDecodeError, struct.error):
        return False


def latest_checkpoint(output: Path) -> str | None:
    checkpoints = []
    for path in output.glob("checkpoint-*"):
        try:
            step = int(path.name.rsplit("-", 1)[1])
        except (IndexError, ValueError):
            continue
        if checkpoint_usable(path):
            checkpoints.append((step, path))
    return str(max(checkpoints)[1]) if checkpoints else None


def run_training(config: BaselineConfig, bench) -> dict:
    from ada_llm.training.finetune_9b import GpuGuard, PreviewWriter

    with bench.phase("runtime_imports"):
        from ada_llm.models.qwen_core import FastLanguageModel, generate_previews, load_model  # Unsloth primeiro
        from transformers import set_seed
        from trl import SFTConfig, SFTTrainer
        from ada_llm.evaluation.benchmark import instrument_trainer
        from ada_llm.data.data_clean import format_dataset, load_data
        from ada_llm.tracking.mlflow_tracking import log_trial_setup
        import mlflow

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
    mlflow.log_params({"train_examples": len(train_data), "validation_examples": len(eval_data)})
    os.environ["HF_MLFLOW_LOG_ARTIFACTS"] = "FALSE"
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
        log_trial_setup(trainer.args, model)
        model.print_trainable_parameters()
    instrument_trainer(trainer, bench)
    resume = latest_checkpoint(out)
    if resume:
        print(f"Retomando treinamento de {resume}")
        mlflow.set_tag("resume_checkpoint", resume)
    with bench.phase("trainer_train_total"):
        result = trainer.train(resume_from_checkpoint=resume)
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
    metrics = {}
    if final_eval.get("eval_loss") is not None:
        metrics["final_eval_loss"] = float(final_eval["eval_loss"])
    for split, values in lengths.items():
        for key in ("exemplos", "truncados", "fracao_truncada", "mediana", "maximo"):
            if values.get(key) is not None:
                metrics[f"tokens_{split}_{key}"] = float(values[key])
    if metrics:
        mlflow.log_metrics(metrics, step=trainer.state.global_step)
    for path in sorted(out.iterdir()):
        if path.is_file():
            mlflow.log_artifact(str(path), artifact_path="run_files")
    print(f"Perda de validação final: {final_eval.get('eval_loss')}")
    print(f"Resultados em {out}")
    return final_eval


def run(config: BaselineConfig, bench) -> dict:
    with bench.phase("runtime_imports"):
        import ada_llm.models.qwen_core as qwen_core  # aplica os patches do Unsloth antes de MLflow/transformers
        import mlflow
        from ada_llm.tracking.mlflow_tracking import configure_tracking

    out = config.output_dir
    out.mkdir(parents=True, exist_ok=True)
    tracking_uri, experiment = configure_tracking(out, config.experiment_name, config.tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    dataset_sha256 = hashlib.sha256(config.dataset.read_bytes()).hexdigest()
    run_id_file = out / "mlflow_run_id.txt"
    run_id = run_id_file.read_text(encoding="utf-8").strip() if run_id_file.is_file() else None
    try:
        run_context = mlflow.start_run(run_id=run_id, run_name=config.nome) if run_id else mlflow.start_run(run_name=config.nome)
    except Exception as error:
        print(f"Aviso: não foi possível reabrir a run MLflow {run_id}: {error}")
        run_context = mlflow.start_run(run_name=config.nome)
    with run_context as active_run:
        run_id_file.write_text(active_run.info.run_id, encoding="utf-8")
        mlflow.log_params({
            "dataset": str(config.dataset), "dataset_sha256": dataset_sha256,
            "model_id": config.model_id, "max_length": config.max_length,
            "eval_ratio": config.eval_ratio, "seed": config.seed,
            "precision": "bf16" if qwen_core.use_bfloat16() else "fp16",
        })
        mlflow.log_dict(asdict(config) | {"output_dir": str(out), "dataset_sha256": dataset_sha256},
                        "baseline_config_mlflow.json")
        mlflow.log_artifact(str(config.dataset), artifact_path="dataset")
        try:
            result = run_training(config, bench)
        except Exception:
            mlflow.set_tag("status", "failed")
            raise
        mlflow.set_tag("status", "completed")
        print(f"MLflow: {tracking_uri}; experimento: {experiment.name}")
        return result


def log_benchmark_artifacts(config: BaselineConfig) -> None:
    """Loga JSON/relatórios/gráficos gerados somente após o fechamento do Benchmark."""
    out = config.output_dir
    benchmarks = out / "benchmarks"
    run_id_file = out / "mlflow_run_id.txt"
    if not benchmarks.is_dir() or not run_id_file.is_file():
        return
    try:
        import mlflow
        from ada_llm.tracking.mlflow_tracking import configure_tracking

        tracking_uri, _ = configure_tracking(out, config.experiment_name, config.tracking_uri)
        mlflow.set_tracking_uri(tracking_uri)
        run_id = run_id_file.read_text(encoding="utf-8").strip()
        with mlflow.start_run(run_id=run_id):
            for directory in sorted(benchmarks.iterdir()):
                if directory.is_dir():
                    mlflow.log_artifacts(str(directory), artifact_path=f"benchmarks/{directory.name}")
        print(f"Artefatos de benchmark registrados no MLflow da run {run_id}")
    except Exception as error:
        print(f"Aviso: não foi possível registrar artefatos de benchmark no MLflow: {error}")


def parse_config(argv=None) -> tuple[BaselineConfig, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True, help="Arquivo .xlsx com colunas question e answer.")
    parser.add_argument("--nome", required=True, help="Nome da rodada; grava em saida/<nome>/.")
    d = BaselineConfig(dataset=Path("."), nome="x")
    parser.add_argument("--model-id", default=d.model_id)
    parser.add_argument("--max-length", type=int, default=d.max_length)
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--min-free-vram", type=float, default=d.min_free_vram_gib)
    parser.add_argument("--experiment-name", default=d.experiment_name)
    parser.add_argument("--tracking-uri", help="Padrão: SQLite em saida/<nome>/mlflow.db.")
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
                            min_free_vram_gib=args.min_free_vram,
                            experiment_name=args.experiment_name, tracking_uri=args.tracking_uri)
    return config, args


def main(argv=None) -> None:
    config, args = parse_config(argv)
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu  # precisa vir antes de qualquer import do torch
    if args.dry_run:
        from ada_llm.data.data_clean import read_examples
        examples = read_examples(config.dataset)
        print(json.dumps(asdict(config) | {"output_dir": str(config.output_dir), "exemplos_validos": len(examples)},
                         default=str, ensure_ascii=False, indent=2))
        return
    if (config.output_dir / "adapter_config.json").exists():
        if (config.output_dir / "comparisons.json").exists():
            raise FileExistsError(f"Já existe um adaptador em {config.output_dir}. Escolha outro --nome.")
        print(f"Aviso: adaptador parcial encontrado em {config.output_dir}; retomando para completar artefatos.")
    from ada_llm.evaluation.benchmark import benchmark_run
    try:
        with benchmark_run("train", config.output_dir) as bench:
            run(config, bench)
    finally:
        log_benchmark_artifacts(config)


if __name__ == "__main__":
    main()
