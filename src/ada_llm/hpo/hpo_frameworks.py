#!/usr/bin/env python3
"""Compara otimizadores de hiperparâmetros no mesmo orçamento, com MLflow.

Otimizadores (todos via Optuna, mesmo espaço de busca, mesmo split e mesmo pruner):
  random  RandomSampler (linha de base da literatura)
  tpe     TPESampler (o mesmo do optuna.py)
  gp      GPSampler (otimização bayesiana com processo gaussiano)
  hebo    HEBOSampler do OptunaHub (pip install optunahub hebo; ver requirements/hpo.txt)

Métricas:
  - eval_loss (entropia cruzada) a cada época: valor intermediário do pruner (ASHA).
  - ROUGE-L F1 nas respostas geradas para uma amostra fixa da validação: objetivo
    a maximizar. ROUGE-1, ROUGE-2, Token-F1 e Exact Match vão junto para o MLflow.
  - Teste separado (fora do HPO): o melhor trial de cada otimizador é avaliado
    nele no final, e é esse número que deve ir para o texto.

Uso:
    python -m ada_llm.hpo.hpo_frameworks --dataset dataset/novo.xlsx --nome cmp-multiclinsum --dry-run
    python -m ada_llm.hpo.hpo_frameworks --dataset dataset/novo.xlsx --nome cmp-multiclinsum --n-trials 12
    python -m ada_llm.hpo.hpo_frameworks --dataset dataset/novo.xlsx --nome cmp-multiclinsum --samplers random,tpe

Tudo fica em saida/<nome>/ (optuna.db, mlflow.db, mlartifacts/, <otimizador>/trial_NNNN/,
comparacao.csv/json/png). Rodar de novo com o mesmo --nome retoma os estudos.
Visualizar: mlflow ui --backend-store-uri sqlite:///saida/<nome>/mlflow.db
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from ada_llm.paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
SAIDA = ROOT / "saida"
NOME_VALIDO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
SAMPLERS = ("random", "tpe", "gp", "hebo")
PRUNERS = ("asha", "median", "none")


# Definições próprias do comparativo: não carrega mais o hpo/optuna.py do projeto original.
PKG_DIR = Path(__file__).resolve().parents[1]   # pasta ada_llm em uso (embutida ou cópia do Ray)
SEARCH_SPACE = {
    "num_train_epochs": [1, 2, 3, 4, 5],
    "learning_rate": {"low": 5e-5, "high": 3e-4, "log": True},
    "warmup_ratio": [0.0, 0.03, 0.05, 0.1],
}
BASELINE = {"num_train_epochs": 1, "learning_rate": 1e-4, "warmup_ratio": 0.05}  # primeiro trial de todo otimizador


def import_optuna():
    """Importa o pacote Optuna instalado, ignorando qualquer arquivo optuna.py local."""
    previous = sys.path[:]
    try:
        sys.path[:] = [p for p in previous if not (Path(p or os.getcwd()) / "optuna.py").is_file()]
        package = importlib.import_module("optuna")
    finally:
        sys.path[:] = previous
    if not hasattr(package, "create_study"):
        raise ImportError("O pacote Optuna foi ocultado por outro arquivo optuna.py.")
    return package


def json_safe(data):
    if isinstance(data, float) and not math.isfinite(data):
        return None
    if isinstance(data, dict):
        return {key: json_safe(value) for key, value in data.items()}
    if isinstance(data, (list, tuple)):
        return [json_safe(value) for value in data]
    return data


def write_json(path, data):
    Path(path).write_text(json.dumps(json_safe(data), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def worker_env():
    env = dict(os.environ)
    src = str(PKG_DIR.parent)
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


class TrialExecutionError(RuntimeError):
    """Falha do processo de treino; registrada sem encerrar os demais trials."""


# ---------------------------------------------------------------- dados

def load_splits(dataset: Path, eval_ratio: float, test_ratio: float, split_seed: int):
    """Treino/validação/teste fixos pela split_seed; o teste nunca entra no HPO."""
    from datasets import Dataset
    from ada_llm.data.data_clean import read_examples

    examples = read_examples(dataset)
    n = len(examples)
    n_test, n_eval = max(1, round(n * test_ratio)), max(1, round(n * eval_ratio))
    if n - n_test - n_eval < 1:
        raise ValueError(f"Dataset pequeno demais ({n} pares) para treino, validação e teste.")
    full = Dataset.from_list(examples)
    first = full.train_test_split(test_size=n_test, seed=split_seed)
    second = first["train"].train_test_split(test_size=n_eval, seed=split_seed)
    return second["train"], second["test"], first["test"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- otimizadores

def distributions(optuna):
    space = SEARCH_SPACE
    return {
        "num_train_epochs": optuna.distributions.CategoricalDistribution(space["num_train_epochs"]),
        "learning_rate": optuna.distributions.FloatDistribution(**space["learning_rate"]),
        "warmup_ratio": optuna.distributions.CategoricalDistribution(space["warmup_ratio"]),
    }


def make_sampler(name: str, optuna, seed: int, n_startup: int = 5):
    if name == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    if name == "tpe":
        return optuna.samplers.TPESampler(seed=seed, n_startup_trials=n_startup)
    if name == "gp":
        return optuna.samplers.GPSampler(seed=seed, n_startup_trials=n_startup)
    if name == "hebo":
        try:
            import optunahub
            module = optunahub.load_module("samplers/hebo")
            return module.HEBOSampler(distributions(optuna), seed=seed)
        except ImportError as error:
            raise ImportError("HEBO precisa de `pip install optunahub hebo` "
                              "(no Python 3.12+: veja o comentário em requirements/hpo.txt).") from error
    raise ValueError(f"Otimizador desconhecido: {name}")


def make_pruner(name: str, optuna):
    if name == "asha":
        return optuna.pruners.SuccessiveHalvingPruner(min_resource=1, reduction_factor=3)
    if name == "median":
        return optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1)
    return optuna.pruners.NopPruner()


def suggest_params(trial) -> dict:
    space = SEARCH_SPACE
    return {
        "num_train_epochs": trial.suggest_categorical("num_train_epochs", space["num_train_epochs"]),
        "learning_rate": trial.suggest_float("learning_rate", **space["learning_rate"]),
        "warmup_ratio": trial.suggest_categorical("warmup_ratio", space["warmup_ratio"]),
        "logging_steps": 5, "weight_decay": 0.0, "lr_scheduler_type": "linear",
    }


def training_kwargs(params: dict, output_dir: Path, seed: int, max_length: int) -> dict:
    from ada_llm.models.precision import precision_kwargs

    return dict(
        output_dir=str(output_dir), dataset_text_field="text", max_length=max_length,
        per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=4,
        **params, eval_strategy="epoch", save_strategy="steps", save_steps=50,
        save_total_limit=2, optim="adamw_8bit",
        **precision_kwargs(), packing=False, gradient_checkpointing=True,
        report_to="mlflow", seed=seed, data_seed=seed, dataset_num_proc=1, disable_tqdm=False,
    )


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


# ---------------------------------------------------------------- geração e métricas

def generate_and_score(model, tokenizer, examples, max_new_tokens: int, desc: str, cache_path: Path | None = None):
    from tqdm.auto import tqdm
    from ada_llm.models.qwen_core import FastLanguageModel, generate_answer
    from ada_llm.evaluation.metricas_texto import score_pairs

    FastLanguageModel.for_inference(model)
    model.eval()
    rows = []
    if cache_path is not None and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cached = []
        for index, row in enumerate(cached):
            if index >= len(examples) or row.get("pergunta") != examples[index]["Question"]:
                break
            rows.append(row)
    for index in tqdm(range(len(rows), len(examples)), desc=desc, unit="resposta",
                      total=len(examples), initial=len(rows)):
        example = examples[index]
        answer, timing = generate_answer(model, tokenizer, example["Question"], max_new_tokens, return_timing=True)
        rows.append({"pergunta": example["Question"], "resposta_dataset": example["Answer"],
                     "resposta_modelo": answer, **timing})
        if cache_path is not None:
            write_json(cache_path, rows)
    metrics = score_pairs([r["resposta_modelo"] for r in rows], [r["resposta_dataset"] for r in rows])

    def percentile(values, quantile):
        values = sorted(values)
        position = (len(values) - 1) * quantile
        lower = int(position)
        upper = min(lower + 1, len(values) - 1)
        fraction = position - lower
        return values[lower] * (1 - fraction) + values[upper] * fraction

    for key in ("ttft_seconds", "ttlt_seconds", "total_latency_seconds", "tpot_seconds", "tokens_per_second", "output_tokens"):
        values = [float(row[key]) for row in rows if key in row]
        if values:
            metrics[f"gen_{key}_mean"] = sum(values) / len(values)
            metrics[f"gen_{key}_p50"] = percentile(values, 0.5)
            metrics[f"gen_{key}_p95"] = percentile(values, 0.95)
    return metrics, rows


# ---------------------------------------------------------------- workers (subprocesso por trial)

def cleanup_checkpoints(out: Path) -> None:
    import shutil
    for checkpoint in out.glob("checkpoint-*"):
        shutil.rmtree(checkpoint, ignore_errors=True)


def ensure_trial_artifacts_logged(out: Path) -> None:
    """Completa upload de artefatos de um trial; seguro repetir após interrupção."""
    import mlflow

    for name in ("history.json", "result.json", "val_respostas.json", "train_results.json",
                 "treino_resumo.json", "trial_config.json", "seed.txt"):
        path = out / name
        if path.is_file():
            mlflow.log_artifact(str(path))
    adapter = out / "adapter"
    if (adapter / "adapter_config.json").is_file():
        mlflow.log_artifacts(str(adapter), artifact_path="adapter")
    (out / "mlflow_artifacts.done").write_text("ok\n", encoding="utf-8")
    cleanup_checkpoints(out)


def run_train_worker(config: dict) -> None:
    from ada_llm.models.qwen_core import FastLanguageModel, load_model  # Unsloth antes de torch/transformers/trl
    from ada_llm.models.precision import precision_dtype
    optuna = import_optuna()
    import torch
    from transformers import TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer
    from ada_llm.data.data_clean import format_dataset
    from ada_llm.tracking.mlflow_tracking import log_trial_results, log_trial_setup, trial_run

    out, seed = Path(config["output_dir"]), config["seed"]
    study = trial = None
    if config.get("study_name") and config.get("trial_id") is not None:
        study = optuna.load_study(study_name=config["study_name"], storage=config["storage"],
                                  pruner=make_pruner(config["pruner"], optuna))
        trial = optuna.trial.Trial(study, config["trial_id"])
    set_seed(seed)
    train_data, eval_data, _ = load_splits(Path(config["dataset"]), config["eval_ratio"],
                                           config["test_ratio"], config["split_seed"])
    rouge_examples = eval_data.select(range(min(config["rouge_samples"], len(eval_data))))

    class PruneOnEvalLoss(TrainerCallback):
        pruned_at = None

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            loss = (metrics or {}).get("eval_loss")
            if loss is None or trial is None:
                return
            epoch = max(1, round(state.epoch or 0))
            trial.report(-float(loss), epoch)  # estudo maximiza: menos loss = valor maior
            if trial.should_prune():
                self.pruned_at = epoch
                control.should_training_stop = True

    with trial_run(config, len(train_data), len(eval_data)):
        import mlflow
        started = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        adapter_dir = out / "adapter"
        summary_path = out / "treino_resumo.json"
        adapter_ready = (adapter_dir / "adapter_config.json").is_file() and summary_path.is_file()
        if adapter_ready:
            print(f"Adaptador já treinado encontrado em {adapter_dir}; pulando para a validação ROUGE.")
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=str(adapter_dir), max_seq_length=config["max_length"], dtype=precision_dtype(),
                load_in_4bit=True, load_in_16bit=False, full_finetuning=False, text_only=True)
            metrics = json.loads(summary_path.read_text(encoding="utf-8"))
            trainer = None
        else:
            model, tokenizer = load_model(config["model_id"], config["max_length"], seed)
            FastLanguageModel.for_training(model)
            args = SFTConfig(**training_kwargs(config["params"], out, seed, config["max_length"]))
            pruning = PruneOnEvalLoss()
            trainer = SFTTrainer(model=model, processing_class=tokenizer, args=args,
                                 train_dataset=format_dataset(train_data, tokenizer),
                                 eval_dataset=format_dataset(eval_data, tokenizer), callbacks=[pruning])
            log_trial_setup(args, model)
            resume = latest_checkpoint(out)
            if resume:
                print(f"Retomando trial de {resume}")
                mlflow.set_tag("resume_checkpoint", resume)
            result = trainer.train(resume_from_checkpoint=resume)
            write_json(out / "history.json", trainer.state.log_history)
            final_eval = next((r for r in reversed(trainer.state.log_history) if "eval_loss" in r), None)
            if final_eval is None or not math.isfinite(float(final_eval["eval_loss"])):
                raise ValueError("O treino não produziu eval_loss finita.")
            metrics = {"final_eval_loss": float(final_eval["eval_loss"]),
                       "training_wall_seconds": time.perf_counter() - started,
                       "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0}
            if pruning.pruned_at is not None:
                metrics["pruned_at_epoch"] = pruning.pruned_at
                mlflow.log_metrics(metrics)
                mlflow.set_tag("optuna_state", "PRUNED")
                write_json(out / "result.json", metrics | {"pruned": True})
                ensure_trial_artifacts_logged(out)
                return
            model.zero_grad(set_to_none=True)
            trainer.optimizer = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            write_json(summary_path, metrics)
            trainer.save_model(str(adapter_dir))
            tokenizer.save_pretrained(str(adapter_dir))
            trainer.save_metrics("train", result.metrics)
            (out / "seed.txt").write_text(str(seed), encoding="utf-8")
        validation_desc = f"ROUGE validação {config.get('context_label', '')}".strip()
        val_metrics, rows = generate_and_score(model, tokenizer, rouge_examples, config["max_new_tokens"], validation_desc,
                                               cache_path=out / "val_respostas.json")
        metrics.update({f"val_{k}": v for k, v in val_metrics.items()})
        write_json(out / "val_respostas.json", rows)
        write_json(out / "result.json", metrics | {"pruned": False})
        mlflow.log_artifact(str(out / "val_respostas.json"))
        log_trial_results(metrics, out, trainer, tokenizer)
        (out / "mlflow_artifacts.done").write_text("ok\n", encoding="utf-8")
        cleanup_checkpoints(out)


def run_test_worker(config: dict) -> None:
    from ada_llm.models.qwen_core import FastLanguageModel
    from ada_llm.models.precision import precision_dtype
    import torch
    from transformers import set_seed
    import mlflow

    set_seed(config["seed"])
    _, _, test_data = load_splits(Path(config["dataset"]), config["eval_ratio"],
                                  config["test_ratio"], config["split_seed"])
    examples = test_data.select(range(min(config["test_samples"], len(test_data))))
    out = Path(config["output_dir"])
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config["adapter_dir"], max_seq_length=config["max_length"], dtype=precision_dtype(),
        load_in_4bit=True, load_in_16bit=False, full_finetuning=False, text_only=True)
    test_desc = f"ROUGE teste {config.get('context_label', '')}".strip()
    metrics, rows = generate_and_score(model, tokenizer, examples, config["max_new_tokens"], test_desc,
                                       cache_path=out / "teste_respostas.json")
    write_json(out / "teste_respostas.json", rows)
    write_json(out / "teste_result.json", metrics)
    mlflow.set_tracking_uri(config["tracking_uri"])
    with mlflow.start_run(run_id=config["run_id"]):
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        mlflow.log_artifact(str(out / "teste_respostas.json"))
        mlflow.log_artifact(str(out / "teste_result.json"))


def _worker_pid_running(pid_path: Path, config_path: Path) -> int | None:
    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except (OSError, ValueError):
        return None
    return pid if str(config_path).encode() in cmdline else None


def spawn_worker(mode: str, config: dict, config_path: Path, log_path: Path) -> int:
    write_json(config_path, config)
    try:
        current = ROOT / "logs" / "hpo-current-worker.log"
        current.unlink(missing_ok=True)
        current.symlink_to(log_path.resolve())
    except OSError:
        pass
    pid_path = config_path.with_suffix(".pid")
    running = _worker_pid_running(pid_path, config_path)
    if running is not None:
        print(f"Worker já estava ativo (pid {running}); aguardando em vez de duplicar o trial.")
        while _worker_pid_running(pid_path, config_path) is not None:
            time.sleep(30)
        expected = Path(config["output_dir"]) / ("result.json" if mode == "train" else "teste_result.json")
        return 0 if expected.exists() else 1
    with log_path.open("a", encoding="utf-8") as log:
        if log_path.stat().st_size:
            log.write(f"\n===== reinício do worker em {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} =====\n")
        process = subprocess.Popen([sys.executable, "-m", "ada_llm.hpo.hpo_frameworks", f"--{mode}-worker", str(config_path)],
                                   cwd=ROOT, env=worker_env(), stdout=log, stderr=subprocess.STDOUT)
        pid_path.write_text(str(process.pid), encoding="utf-8")
        return process.wait()


# ---------------------------------------------------------------- controlador

def experiment_spec(args, dataset: Path) -> dict:
    files = [PKG_DIR / "data" / "data_clean.py", PKG_DIR / "models" / "qwen_core.py", PKG_DIR / "evaluation" / "metricas_texto.py",
             PKG_DIR / "models" / "precision.py", PKG_DIR / "tracking" / "mlflow_tracking.py", Path(__file__)]
    return {
        "schema_version": 1, "dataset": str(dataset), "dataset_sha256": sha256(dataset),
        "model_id": args.model_id, "max_length": args.max_length, "eval_ratio": args.eval_ratio,
        "test_ratio": args.test_ratio, "split_seed": args.split_seed, "seed": args.seed,
        "pruner": args.pruner, "rouge_samples": args.rouge_samples, "max_new_tokens": args.max_new_tokens,
        "objective": "maximize val_rouge_l", "intermediate": "-eval_loss por época",
        "search_space": SEARCH_SPACE, "code_sha256": {p.name: sha256(p) for p in files},
    }


def run_sampler(name, args, optuna, mlflow, output, storage, tracking_uri, common) -> dict:
    study_name = f"{args.nome}-{name}"
    study = optuna.create_study(study_name=study_name, storage=storage, direction="maximize",
                                load_if_exists=True, sampler=make_sampler(name, optuna, args.seed),
                                pruner=make_pruner(args.pruner, optuna))
    if not study.trials:
        study.enqueue_trial(BASELINE)
    sampler_dir = output / name
    sampler_dir.mkdir(exist_ok=True)
    started = time.perf_counter()
    run_id_file = sampler_dir / "mlflow_run_id.txt"
    run_id = run_id_file.read_text(encoding="utf-8").strip() if run_id_file.is_file() else None
    try:
        sampler_context = (mlflow.start_run(run_id=run_id, run_name=name, nested=True) if run_id else
                           mlflow.start_run(run_name=name, nested=True))
    except Exception as error:
        print(f"Aviso: não foi possível reabrir a run MLflow {run_id}: {error}")
        sampler_context = mlflow.start_run(run_name=name, nested=True)
    with sampler_context as sampler_run:
        run_id_file.write_text(sampler_run.info.run_id, encoding="utf-8")
        mlflow.set_tags({"otimizador": name, "comparacao": args.nome})

        def objective(trial):
            params = suggest_params(trial)
            attrs = trial.user_attrs
            trial_dir = Path(attrs.get("output_dir") or sampler_dir / f"trial_{trial.number:04d}")
            trial_dir.mkdir(exist_ok=True)
            run_id = attrs.get("mlflow_run_id")
            run_context = (mlflow.start_run(run_id=run_id, nested=True) if run_id else
                           mlflow.start_run(run_name=f"{name}_trial_{trial.number:04d}", nested=True))
            with run_context as run:
                trial.set_user_attr("mlflow_run_id", run.info.run_id)
                trial.set_user_attr("output_dir", str(trial_dir))
                mlflow.set_tags({"otimizador": name, "optuna_trial": trial.number, "model_id": args.model_id})
                result_path = trial_dir / "result.json"
                if not result_path.exists():
                    config = common | dict(params=params, output_dir=str(trial_dir), run_id=run.info.run_id,
                                           study_name=study_name, trial_id=trial._trial_id)
                    code = spawn_worker("train", config, trial_dir / "trial_config.json", trial_dir / "worker.log")
                    if code and not result_path.exists():
                        print(f"Trial {trial.number} falhou; tentando retomar uma vez do último checkpoint.")
                        code = spawn_worker("train", config, trial_dir / "trial_config.json", trial_dir / "worker.log")
                    mlflow.log_artifact(str(trial_dir / "worker.log"))
                    if code and not result_path.exists():
                        raise TrialExecutionError(f"Trial {trial.number} falhou. Veja {trial_dir / 'worker.log'}")
                if result_path.exists() and not (trial_dir / "mlflow_artifacts.done").exists():
                    try:
                        ensure_trial_artifacts_logged(trial_dir)
                    except Exception as error:
                        print(f"Aviso: trial {trial.number} terminou, mas o upload MLflow falhou: {error}")
                        try:
                            mlflow.set_tag("artifact_upload_error", str(error)[:1000])
                        except Exception:
                            pass
                result = json.loads(result_path.read_text(encoding="utf-8"))
                trial.set_user_attr("final_eval_loss", result["final_eval_loss"])
                if result.get("pruned"):
                    raise optuna.TrialPruned(f"Podado na época {result['pruned_at_epoch']}")
                for key in ("val_rouge_1", "val_rouge_2", "val_token_f1", "val_exact_match"):
                    trial.set_user_attr(key, result[key])
                value = float(result["val_rouge_l"])
                if not math.isfinite(value):
                    raise TrialExecutionError("ROUGE-L não finita.")
                return value

        def recover_interrupted_trials():
            states = optuna.trial.TrialState
            for frozen in [t for t in study.trials if t.state == states.RUNNING]:
                print(f"Retomando trial interrompido {frozen.number} de {name}")
                trial = optuna.trial.Trial(study, frozen._trial_id)
                try:
                    value = objective(trial)
                except optuna.TrialPruned:
                    study.tell(trial, state=states.PRUNED)
                except Exception as error:
                    print(f"Trial {frozen.number} falhou na retomada: {error}")
                    study.tell(trial, state=states.FAIL)
                else:
                    study.tell(trial, value)

        recover_interrupted_trials()
        done = sum(t.state.is_finished() for t in study.trials)
        remaining = max(0, args.n_trials - done)
        study.optimize(objective, n_trials=remaining, n_jobs=1, catch=(TrialExecutionError,))
        summary = summarize_study(name, study, optuna, time.perf_counter() - started)
        write_trials_csv(study, sampler_dir / "trials.csv")
        mlflow.log_artifact(str(sampler_dir / "trials.csv"))
        for plot in write_sampler_plots(study, sampler_dir):
            mlflow.log_artifact(str(plot))
        if summary["best_trial"] is not None and not args.skip_test:
            best = study.best_trial
            test_dir = Path(best.user_attrs["output_dir"])
            test_result = test_dir / "teste_result.json"
            if not test_result.exists():
                config = common | dict(adapter_dir=str(test_dir / "adapter"), output_dir=str(test_dir),
                                       run_id=sampler_run.info.run_id)
                code = spawn_worker("test", config, test_dir / "test_config.json", test_dir / "test_worker.log")
                if code:
                    print(f"Avaliação de teste de {name} falhou; tentando retomar uma vez do cache de geração.")
                    code = spawn_worker("test", config, test_dir / "test_config.json", test_dir / "test_worker.log")
                if code:
                    print(f"Aviso: avaliação de teste de {name} falhou; veja {test_dir / 'test_worker.log'}")
            for artifact_name in ("test_config.json", "test_worker.log"):
                artifact = test_dir / artifact_name
                if artifact.is_file():
                    mlflow.log_artifact(str(artifact))
            if test_result.exists():
                summary.update({f"test_{k}": v for k, v in
                                json.loads(test_result.read_text(encoding="utf-8")).items()})
        mlflow.log_metrics({k: v for k, v in summary.items()
                            if isinstance(v, (int, float)) and not isinstance(v, bool) and v is not None})
    return summary


def summarize_study(name, study, optuna, wall_seconds) -> dict:
    states = optuna.trial.TrialState
    complete = [t for t in study.trials if t.state == states.COMPLETE]
    best = max(complete, key=lambda t: t.value) if complete else None
    curve, running = [], -math.inf
    for t in sorted(study.trials, key=lambda t: t.number):
        if t.state == states.COMPLETE:
            running = max(running, t.value)
        curve.append(running if running > -math.inf else None)
    return {
        "otimizador": name, "trials": len(study.trials), "completos": len(complete),
        "podados": sum(t.state == states.PRUNED for t in study.trials),
        "falhos": sum(t.state == states.FAIL for t in study.trials),
        "best_trial": best.number if best else None,
        "best_val_rouge_l": best.value if best else None,
        "best_final_eval_loss": best.user_attrs.get("final_eval_loss") if best else None,
        "best_params": best.params if best else None, "wall_seconds": wall_seconds,
        "curva_melhor_rouge_l": curve,
    }


def write_sampler_plots(study, sampler_dir: Path) -> list[Path]:
    """Gera PNGs locais de loss por trial e ROUGE-L final do estudo."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    paths = []
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=False)
    plotted = False
    for trial in sorted(study.trials, key=lambda t: t.number):
        output_dir = trial.user_attrs.get("output_dir")
        if not output_dir:
            continue
        history_path = Path(output_dir) / "history.json"
        if not history_path.is_file():
            continue
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        train = [(row.get("step"), row["loss"]) for row in history if row.get("loss") is not None]
        evaluation = [(row.get("epoch"), row["eval_loss"]) for row in history if row.get("eval_loss") is not None]
        label = f"trial {trial.number}"
        if train:
            axes[0].plot([x for x, _ in train], [y for _, y in train], linewidth=1.1, alpha=0.8, label=label)
            plotted = True
        if evaluation:
            axes[1].plot([x for x, _ in evaluation], [y for _, y in evaluation], marker="o", label=label)
            plotted = True
    if plotted:
        axes[0].set(xlabel="step", ylabel="loss treino", title=f"{sampler_dir.name}: loss de treino por trial")
        axes[1].set(xlabel="época", ylabel="eval_loss", title="entropia cruzada de validação")
        for ax in axes:
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7, ncol=3)
        fig.tight_layout()
        path = sampler_dir / "loss_trials.png"
        fig.savefig(path, dpi=130)
        paths.append(path)
    plt.close(fig)

    complete = [t for t in sorted(study.trials, key=lambda t: t.number) if t.value is not None]
    if complete:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.bar([str(t.number) for t in complete], [t.value for t in complete], color="#3b82f6")
        ax.set(xlabel="trial", ylabel="ROUGE-L validação", title=f"{sampler_dir.name}: objetivo final por trial")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        path = sampler_dir / "rouge_trials.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        paths.append(path)
    return paths


def write_trials_csv(study, path: Path) -> None:
    keys = sorted({k for t in study.trials for k in t.params})
    attrs = ["final_eval_loss", "val_rouge_1", "val_rouge_2", "val_token_f1", "val_exact_match", "mlflow_run_id"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["trial", "state", "val_rouge_l"] + attrs + keys)
        writer.writeheader()
        for t in study.trials:
            writer.writerow({"trial": t.number, "state": t.state.name, "val_rouge_l": t.value,
                             **{a: t.user_attrs.get(a) for a in attrs}, **t.params})


def write_comparison(summaries: list[dict], output: Path) -> list[Path]:
    columns = ["otimizador", "trials", "completos", "podados", "falhos", "best_trial", "best_val_rouge_l",
               "best_final_eval_loss", "test_rouge_l", "test_rouge_1", "test_rouge_2", "test_token_f1",
               "test_exact_match", "wall_seconds", "best_params"]
    write_json(output / "comparacao.json", summaries)
    with (output / "comparacao.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in summaries:
            writer.writerow(row | {"best_params": json.dumps(row.get("best_params"), ensure_ascii=False)})
    paths = [output / "comparacao.json", output / "comparacao.csv"]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return paths
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for row in summaries:
        curve = row["curva_melhor_rouge_l"]
        ax.plot(range(1, len(curve) + 1), [math.nan if v is None else v for v in curve], marker="o", label=row["otimizador"])
    ax.set(xlabel="trial", ylabel="melhor ROUGE-L na validação", title="Melhor ROUGE-L acumulado por otimizador")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "comparacao.png", dpi=120)
    plt.close(fig)
    return paths + [output / "comparacao.png"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, help="Arquivo .xlsx com colunas question e answer.")
    parser.add_argument("--nome", help="Nome da comparação; grava em saida/<nome>/.")
    parser.add_argument("--samplers", default=",".join(SAMPLERS), help=f"Lista separada por vírgula: {','.join(SAMPLERS)}.")
    parser.add_argument("--n-trials", type=int, default=12, help="Orçamento de trials por otimizador (igual para todos).")
    parser.add_argument("--pruner", choices=PRUNERS, default="asha", help="Pruner por eval_loss, igual para todos.")
    parser.add_argument("--model-id", default="unsloth/Qwen3.5-9B")
    parser.add_argument("--max-length", type=int, default=768, help="Para resumos clínicos longos, use ~2048.")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--rouge-samples", type=int, default=64, help="Exemplos fixos da validação usados no ROUGE-L.")
    parser.add_argument("--test-samples", type=int, default=200, help="Exemplos do teste separado (no final).")
    parser.add_argument("--eval-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42, help="Fixa a divisão treino/validação/teste.")
    parser.add_argument("--seed", type=int, default=42, help="Seed do treino e dos otimizadores.")
    parser.add_argument("--experiment-name", default="ada-comparacao-otimizadores")
    parser.add_argument("--tracking-uri", help="Padrão: SQLite em saida/<nome>/mlflow.db.")
    parser.add_argument("--skip-test", action="store_true", help="Não avalia o melhor trial no teste separado.")
    parser.add_argument("--gpu", help="Índice da GPU (CUDA_VISIBLE_DEVICES).")
    parser.add_argument("--dry-run", action="store_true", help="Confere dataset e splits e mostra o plano, sem treinar.")
    parser.add_argument("--train-worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--test-worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.train_worker or args.test_worker:
        return args
    if args.dataset is None or args.nome is None:
        parser.error("--dataset e --nome são obrigatórios fora do modo worker.")
    if not NOME_VALIDO.match(args.nome):
        parser.error("--nome deve ter só letras, números, ponto, hífen ou sublinhado (sem barras).")
    args.dataset = args.dataset.expanduser().resolve()
    if args.dataset.suffix.lower() != ".xlsx" or not args.dataset.is_file():
        parser.error(f"--dataset deve ser um arquivo .xlsx existente: {args.dataset}")
    args.sampler_list = [s.strip() for s in args.samplers.split(",") if s.strip()]
    unknown = sorted(set(args.sampler_list) - set(SAMPLERS))
    if unknown or not args.sampler_list:
        parser.error(f"--samplers inválido: {unknown or 'vazio'}. Opções: {', '.join(SAMPLERS)}.")
    if args.n_trials < 1 or args.rouge_samples < 1 or args.test_samples < 1 or args.max_length < 1:
        parser.error("n-trials, rouge-samples, test-samples e max-length devem ser positivos.")
    if not (0 < args.eval_ratio < 1 and 0 < args.test_ratio < 1 and args.eval_ratio + args.test_ratio < 1):
        parser.error("eval-ratio e test-ratio devem estar entre 0 e 1 e somar menos que 1.")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if args.train_worker:
        run_train_worker(json.loads(args.train_worker.read_text(encoding="utf-8")))
        return
    if args.test_worker:
        run_test_worker(json.loads(args.test_worker.read_text(encoding="utf-8")))
        return
    output = SAIDA / args.nome
    spec = experiment_spec(args, args.dataset)
    if args.dry_run:
        train, val, test = load_splits(args.dataset, args.eval_ratio, args.test_ratio, args.split_seed)
        print(json.dumps(spec | {"otimizadores": args.sampler_list, "n_trials_por_otimizador": args.n_trials,
                                 "split": {"treino": len(train), "validacao": len(val), "teste": len(test)},
                                 "output_dir": str(output)}, ensure_ascii=False, indent=2))
        return
    optuna = import_optuna()
    import mlflow
    from ada_llm.tracking.mlflow_tracking import configure_tracking

    output.mkdir(parents=True, exist_ok=True)
    signature = output / "study_config.json"
    if signature.exists() and json.loads(signature.read_text(encoding="utf-8")) != spec:
        raise ValueError("Dataset, código ou configuração mudaram desde a última execução. Use outro --nome.")
    write_json(signature, spec)
    tracking_uri, experiment = configure_tracking(output, args.experiment_name, args.tracking_uri)
    storage = f"sqlite:///{output / 'optuna.db'}"
    common = dict(dataset=str(args.dataset), eval_ratio=args.eval_ratio, test_ratio=args.test_ratio,
                  split_seed=args.split_seed, seed=args.seed, model_id=args.model_id, max_length=args.max_length,
                  max_new_tokens=args.max_new_tokens, rouge_samples=args.rouge_samples,
                  test_samples=args.test_samples, pruner=args.pruner, storage=storage, tracking_uri=tracking_uri)
    summaries = []
    parent_run_id_file = output / "mlflow_run_id.txt"
    parent_run_id = parent_run_id_file.read_text(encoding="utf-8").strip() if parent_run_id_file.is_file() else None
    try:
        parent_context = (mlflow.start_run(run_id=parent_run_id, run_name=args.nome) if parent_run_id else
                          mlflow.start_run(run_name=args.nome))
    except Exception as error:
        print(f"Aviso: não foi possível reabrir a run MLflow {parent_run_id}: {error}")
        parent_context = mlflow.start_run(run_name=args.nome)
    with parent_context as parent_run:
        parent_run_id_file.write_text(parent_run.info.run_id, encoding="utf-8")
        mlflow.log_dict(spec, "study_config.json")
        mlflow.log_artifact(str(args.dataset), artifact_path="dataset")
        mlflow.log_params({"otimizadores": ",".join(args.sampler_list), "n_trials": args.n_trials,
                           "pruner": args.pruner, "max_length": args.max_length})
        for name in args.sampler_list:
            print(f"\n=== Otimizador: {name} ===")
            try:
                summaries.append(run_sampler(name, args, optuna, mlflow, output, storage, tracking_uri, common))
            except Exception as error:
                print(f"ERRO: otimizador {name} falhou: {error}")
                summaries.append({"otimizador": name, "trials": 0, "completos": 0, "podados": 0, "falhos": 0,
                                  "best_trial": None, "best_val_rouge_l": None, "best_final_eval_loss": None,
                                  "best_params": None, "wall_seconds": 0.0, "curva_melhor_rouge_l": [],
                                  "error": str(error)[:1000]})
        for path in write_comparison(summaries, output):
            mlflow.log_artifact(str(path))
    for row in summaries:
        print(f"{row['otimizador']:>7}: melhor ROUGE-L val={row['best_val_rouge_l']} "
              f"teste={row.get('test_rouge_l')} (trial {row['best_trial']}, {row['podados']} podados)")
    print(f"Resultados: {output}\nMLflow: {tracking_uri}; experimento: {experiment.name}")


if __name__ == "__main__":
    main()
