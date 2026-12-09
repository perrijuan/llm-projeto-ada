"""Busca de hiperparâmetros QLoRA com Optuna e rastreamento no MLflow.

Uso: python -m ada_llm.hpo.optuna --dry-run; python -m ada_llm.hpo.optuna --n-trials 12
Cada trial roda em um processo separado, começando do mesmo modelo base.
"""

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from ada_llm.training.train import DATASET_PATH, EVAL_RATIO, MAX_LENGTH, MODEL_ID
from ada_llm.tracking.mlflow_tracking import configure_tracking, trial_run, log_trial_setup, log_trial_results

from ada_llm.paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
DEFAULT_OUTPUT = ROOT / "saida" / "hpo"
SEARCH_SPACE = {
    "num_train_epochs": [1, 2, 3,4,5],
    "learning_rate": {"low": 5e-5, "high": 3e-4, "log": True},
    "warmup_ratio": [0.0, 0.03, 0.05, 0.1],
}
BASELINE = {"num_train_epochs": 1, "learning_rate": 1e-4, "warmup_ratio": 0.05}


def worker_env():
    env = dict(os.environ)
    src = str(ROOT / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


class TrialExecutionError(RuntimeError):
    """Falha do processo de treino; registrada sem encerrar os demais trials."""


def import_optuna():
    """Evita que este arquivo optuna.py esconda o pacote instalado de mesmo nome."""
    previous = sys.path[:]
    try:
        sys.path[:] = [p for p in previous if Path(p or os.getcwd()).resolve() != ROOT]
        package = importlib.import_module("optuna")
    finally:
        sys.path[:] = previous
    if not hasattr(package, "create_study"):
        raise ImportError("O pacote Optuna foi ocultado por outro arquivo optuna.py.")
    return package


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def suggest_params(trial, tune_logging=False, extended=False):
    params = {
        "num_train_epochs": trial.suggest_categorical("num_train_epochs", SEARCH_SPACE["num_train_epochs"]),
        "learning_rate": trial.suggest_float("learning_rate", **SEARCH_SPACE["learning_rate"]),
        "warmup_ratio": trial.suggest_categorical("warmup_ratio", SEARCH_SPACE["warmup_ratio"]),
        "logging_steps": trial.suggest_categorical("logging_steps", [5, 10, 20]) if tune_logging else 5,
    }
    params["weight_decay"] = trial.suggest_categorical("weight_decay", [0.0, 0.01, 0.05]) if extended else 0.0
    params["lr_scheduler_type"] = trial.suggest_categorical("lr_scheduler_type", ["linear", "cosine"]) if extended else "linear"
    return params


def experiment_spec(seed, tune_logging, extended, model_id=MODEL_ID):
    # A assinatura impede misturar dados, código ou espaços diferentes ao retomar um estudo.
    paths = [DATASET_PATH, ROOT / "src" / "ada_llm" / "training" / "train.py", ROOT / "src" / "ada_llm" / "data" / "data_clean.py", ROOT / "src" / "ada_llm" / "models" / "qwen_core.py", ROOT / "src" / "ada_llm" / "tracking" / "mlflow_tracking.py", Path(__file__)]
    fingerprints = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return {
        "schema_version": 1, "model_id": model_id, "max_length": MAX_LENGTH,
        "eval_ratio": EVAL_RATIO, "seed": seed, "objective": "final_eval_loss",
        "search_space": SEARCH_SPACE, "tune_logging_steps": tune_logging,
        "extended": extended, "fingerprints": fingerprints,
    }


def training_kwargs(params, output_dir, seed):
    from ada_llm.models.precision import precision_kwargs

    return dict(
        output_dir=str(output_dir), dataset_text_field="text", max_length=MAX_LENGTH,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=4, **params,
        eval_strategy="epoch", save_strategy="no", optim="adamw_8bit",
        **precision_kwargs(), packing=False, gradient_checkpointing=True,
        report_to="mlflow", seed=seed, data_seed=seed, dataset_num_proc=1,
    )


def run_worker(config_path):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    # Unsloth deve ser importado antes de torch/transformers/peft/trl.
    from ada_llm.models.qwen_core import load_model
    import torch
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer
    from ada_llm.data.data_clean import load_data, format_dataset

    output = Path(config["output_dir"])
    seed = config["seed"]
    set_seed(seed)
    train_data, eval_data = load_data(DATASET_PATH, EVAL_RATIO, seed)
    with trial_run(config, len(train_data), len(eval_data)):
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        # trial_config.json antigos não têm model_id: usam o modelo padrão.
        model, tokenizer = load_model(config.get("model_id", MODEL_ID), MAX_LENGTH, seed)
        args = SFTConfig(**training_kwargs(config["params"], output, seed))
        trainer = SFTTrainer(
            model=model, processing_class=tokenizer, args=args,
            train_dataset=format_dataset(train_data, tokenizer),
            eval_dataset=format_dataset(eval_data, tokenizer),
        )
        log_trial_setup(args, model)
        result = trainer.train()
        # eval_strategy=epoch já avaliou os pesos finais: não repete a avaliação.
        final_eval = next((row for row in reversed(trainer.state.log_history) if "eval_loss" in row), None)
        if final_eval is None or not math.isfinite(float(final_eval["eval_loss"])):
            raise ValueError("O treino não produziu eval_loss final finita.")
        metrics = {"final_eval_loss": float(final_eval["eval_loss"]),
                   "training_wall_seconds": time.perf_counter() - started,
                   "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3}
        trainer.save_model(str(output / "adapter"))
        tokenizer.save_pretrained(str(output / "adapter"))
        (output / "seed.txt").write_text(str(seed), encoding="utf-8")
        trainer.save_metrics("train", result.metrics)
        write_json(output / "history.json", trainer.state.log_history)
        write_json(output / "result.json", metrics)
        log_trial_results(metrics, output, trainer, tokenizer,
                          package_model=config["log_transformers_model"])


def export_study(study, optuna, mlflow, output):
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    keys = sorted({key for trial in study.trials for key in trial.params})
    with (output / "trials.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["trial", "state", "final_eval_loss", "mlflow_run_id"] + keys)
        writer.writeheader()
        for trial in study.trials:
            writer.writerow(dict(trial=trial.number, state=trial.state.name,
                                 final_eval_loss=trial.value, mlflow_run_id=trial.user_attrs.get("mlflow_run_id"), **trial.params))
    mlflow.log_artifact(str(output / "trials.csv"))
    if not completed:
        print("Nenhum trial concluído; confira worker.log em cada pasta.")
        return
    best = study.best_trial
    write_json(output / "best_params.json", {
        "trial": best.number, "final_eval_loss": best.value,
        "params": best.params, "output_dir": best.user_attrs["output_dir"],
        "mlflow_run_id": best.user_attrs["mlflow_run_id"],
        "full_config": str(Path(best.user_attrs["output_dir"]) / "trial_config.json"),
    })
    mlflow.log_artifact(str(output / "best_params.json"))
    mlflow.log_metric("best_final_eval_loss", best.value)
    print(f"Melhor trial: {best.number}; eval_loss final: {best.value}; parâmetros: {best.params}")
    if len(completed) < 2:
        return
    try:
        import optuna.visualization as viz
        for name, figure in (("history", viz.plot_optimization_history(study)),
                             ("parallel", viz.plot_parallel_coordinate(study)),
                             ("slice", viz.plot_slice(study))):
            path = output / f"{name}.html"
            figure.write_html(str(path), include_plotlyjs=True)
            mlflow.log_artifact(str(path), artifact_path="plots")
        importances = optuna.importance.get_param_importances(
            study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=42))
        write_json(output / "param_importances.json", importances)
        mlflow.log_artifact(str(output / "param_importances.json"))
        path = output / "importances.html"
        viz.plot_param_importances(study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=42)).write_html(str(path))
        mlflow.log_artifact(str(path), artifact_path="plots")
    except (ImportError, ValueError, RuntimeError) as error:
        print(f"Aviso: análise gráfica/importância indisponível neste estudo: {error}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-trials", type=int, default=12, help="Quantidade de novos trials nesta execução.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-id", default=MODEL_ID, help=f"Modelo base do Hugging Face (padrão: {MODEL_ID}).")
    parser.add_argument("--study-name", default="qwen35-4b-hpo")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tracking-uri", help="Padrão: SQLite local em output-dir/mlflow.db.")
    parser.add_argument("--experiment-name", default="ada-qlora-optuna")
    parser.add_argument("--tune-logging-steps", action="store_true", help="Varia 5/10/20; estuda custo de logging, não qualidade diretamente.")
    parser.add_argument("--extended", action="store_true", help="Também varia weight_decay e lr_scheduler_type.")
    parser.add_argument("--log-transformers-model", action="store_true", help="Também tenta empacotar o modelo no flavor Transformers do MLflow.")
    parser.add_argument("--dry-run", action="store_true", help="Mostra o plano sem treinar, instalar dependências ou criar estudo.")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        run_worker(args.worker)
        return
    if args.n_trials < 1 or not 0 <= args.seed < 2**32:
        parser.error("n-trials deve ser positivo e seed deve estar entre 0 e 2**32 - 1.")
    # Diretório por estudo: impede sobreposição entre estudos diferentes.
    if not args.study_name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in args.study_name):
        parser.error("study-name deve conter apenas letras, números, hífen e sublinhado.")
    output = args.output_dir.resolve()
    study_output = output / args.study_name
    spec = experiment_spec(args.seed, args.tune_logging_steps, args.extended, args.model_id)
    if args.dry_run:
        print(json.dumps(dict(study=spec, new_trials=args.n_trials, output_dir=str(study_output),
                              logging_steps="5/10/20" if args.tune_logging_steps else 5), ensure_ascii=False, indent=2))
        return
    optuna = import_optuna()
    import mlflow
    output.mkdir(parents=True, exist_ok=True)
    study_output.mkdir(exist_ok=True)
    signature = study_output / "study_config.json"
    if signature.exists() and json.loads(signature.read_text()) != spec:
        raise ValueError("Dados, código, seed ou espaço de busca mudaram. Use outro --study-name.")
    write_json(signature, spec)
    tracking_uri, experiment = configure_tracking(output, args.experiment_name, args.tracking_uri)
    # SQLite local com trials sequenciais: uma única GPU por vez.
    study = optuna.create_study(
        study_name=args.study_name, storage=f"sqlite:///{output / 'optuna.db'}",
        direction="minimize", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=5),
        pruner=optuna.pruners.NopPruner(),
    )
    if not study.trials:
        baseline = dict(BASELINE)
        if args.tune_logging_steps:
            baseline["logging_steps"] = 5
        if args.extended:
            baseline.update(weight_decay=0.0, lr_scheduler_type="linear")
        study.enqueue_trial(baseline)
    with mlflow.start_run(run_name=args.study_name):
        mlflow.log_dict(spec, "study_config.json")

        def objective(trial):
            params = suggest_params(trial, args.tune_logging_steps, args.extended)
            trial_dir = study_output / f"trial_{trial.number:04d}"
            trial_dir.mkdir(exist_ok=False)
            with mlflow.start_run(run_name=f"trial_{trial.number:04d}", nested=True) as run:
                trial.set_user_attr("mlflow_run_id", run.info.run_id)
                trial.set_user_attr("output_dir", str(trial_dir))
                mlflow.set_tags({"optuna_trial": trial.number, "optuna_study": args.study_name, "model_id": args.model_id})
                config = dict(params=params, seed=args.seed, output_dir=str(trial_dir), model_id=args.model_id,
                              tracking_uri=tracking_uri, run_id=run.info.run_id,
                              log_transformers_model=args.log_transformers_model)
                config_path = trial_dir / "trial_config.json"
                write_json(config_path, config)
                with (trial_dir / "worker.log").open("w", encoding="utf-8") as log:
                    result = subprocess.run([sys.executable, "-m", "ada_llm.hpo.optuna", "--worker", str(config_path)],
                                            cwd=ROOT, env=worker_env(), stdout=log, stderr=subprocess.STDOUT, check=False)
                mlflow.log_artifact(str(trial_dir / "worker.log"))
                if result.returncode:
                    raise TrialExecutionError(f"Trial {trial.number} falhou. Consulte {trial_dir / 'worker.log'}")
                metrics = json.loads((trial_dir / "result.json").read_text())
                value = float(metrics["final_eval_loss"])
                if not math.isfinite(value):
                    raise TrialExecutionError("eval_loss não finita.")
                return value

        study.optimize(objective, n_trials=args.n_trials, n_jobs=1, catch=(TrialExecutionError,))
        export_study(study, optuna, mlflow, study_output)
    print(f"Resultados: {study_output}")
    print(f"MLflow: {tracking_uri}; experimento: {experiment.name}")


if __name__ == "__main__":
    main()


