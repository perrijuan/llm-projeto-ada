#!/usr/bin/env python3
"""Comparativo Optuna × Hyperopt × Ray Tune no MultiClinSum2.

O script baixa/prepara o dataset em ./dados_multiclinsum2, compara os modelos
9B e 4B e registra métricas de texto e latência no MLflow. A execução é sequencial
(um trial por vez) porque cada trial usa a GPU inteira.

Métricas de validação/teste:
  ROUGE-1, ROUGE-2, ROUGE-L, Token-F1, Exact Match, TTFT, TTLT/tempo total,
  TPOT e tokens/s (média, P50 e P95).

Exemplo:
    python codigo/hpo_comparativo.py --nome cmp-frameworks-mcs2 --max-length 2048 --dry-run
    python codigo/hpo_comparativo.py --nome cmp-frameworks-mcs2 --max-length 2048

Para retomar, rode o mesmo comando com o mesmo --nome. Trials concluídos são
reutilizados; trials interrompidos continuam dos checkpoints do Trainer.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
import time

PACKAGE_DIR = Path(__file__).resolve().parents[1]
# Teste isolado: o ada_llm vem embutido em comparativo_frameworks/src/ada_llm,
# então esta pasta roda sozinha, sem o resto do repositório e sem pip install -e.
ROOT = PACKAGE_DIR
SRC = ROOT / "src"
for import_path in (SRC, ROOT):
    if str(import_path) in sys.path:
        sys.path.remove(str(import_path))
    sys.path.insert(0, str(import_path))
sys.path.remove(str(SRC)); sys.path.insert(0, str(SRC))  # a cópia embutida vence qualquer ada_llm instalado
if not (SRC / "ada_llm" / "__init__.py").is_file():
    sys.exit(f"Falta a cópia embutida do ada_llm em {SRC / 'ada_llm'}. Baixe de novo a pasta comparativo_frameworks inteira.")

OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "UNSLOTH_DISABLE_STATISTICS": "1", "RAY_USAGE_STATS_ENABLED": "0",
}
# Offline por padrão (modelos no cache do HF, dataset local). Use --online para permitir downloads.
if "--online" not in sys.argv[1:]:
    for _key, _value in OFFLINE_ENV.items():
        os.environ.setdefault(_key, _value)

from ada_llm.hpo.hpo_frameworks import (  # noqa: E402
    BASELINE, SEARCH_SPACE, import_optuna, write_json, load_splits,
    spawn_worker, ensure_trial_artifacts_logged, suggest_params,
)

FRAMEWORKS = ("optuna", "hyperopt", "ray")
DEFAULT_MODELS = "unsloth/Qwen3.5-9B,unsloth/Qwen3.5-4B"
NOME_VALIDO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
ZENODO_RECORD = "23951690"
ZIP_NAME = "multiclinsum2_test_set_with_summaries.zip"
ZIP_MD5 = "1902170abacd76e3ddfe5f8b7b2bc1e3"


def model_tag(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model_id.rsplit("/", 1)[-1]).strip("-")


def fixed_params(params: dict) -> dict:
    return dict(params) | {"logging_steps": 5, "weight_decay": 0.0, "lr_scheduler_type": "linear"}




def offline_env() -> dict:
    """Variáveis de modo offline já definidas no ambiente, para repassar aos workers."""
    return {key: os.environ[key] for key in OFFLINE_ENV if key in os.environ}


def numeric_metrics(result: dict) -> dict:
    return {k: float(v) for k, v in result.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))}


def ensure_dataset(data_dir: Path) -> Path:
    """Baixa o zip do Zenodo e converte para xlsx na pasta separada do comparativo."""
    import requests
    from tqdm.auto import tqdm

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / ZIP_NAME
    xlsx_path = data_dir / "multiclinsum2.xlsx"
    if xlsx_path.is_file():
        return xlsx_path
    if not zip_path.is_file() and os.environ.get("HF_HUB_OFFLINE") == "1":
        raise FileNotFoundError(
            f"Modo offline: coloque {ZIP_NAME} ou multiclinsum2.xlsx em {data_dir}, ou use --dataset.")
    if not zip_path.is_file():
        print(f"Baixando {ZIP_NAME} para {zip_path}")
        meta = requests.get(f"https://zenodo.org/api/records/{ZENODO_RECORD}/files", timeout=60).json()
        entry = next(item for item in meta["entries"] if item["key"] == ZIP_NAME)
        url = f"https://zenodo.org/api/files/{entry['bucket_id']}/{ZIP_NAME}"
        part = zip_path.with_suffix(".part")
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length") or entry.get("size") or 0)
            with part.open("wb") as stream, tqdm(total=total, unit="B", unit_scale=True, desc="dataset") as bar:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        stream.write(chunk)
                        bar.update(len(chunk))
        digest = hashlib.md5(part.read_bytes()).hexdigest()
        if digest != ZIP_MD5:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"MD5 do zip divergente: {digest}; esperado {ZIP_MD5}")
        part.rename(zip_path)
    print(f"Convertendo {zip_path} para {xlsx_path}")
    subprocess.run([sys.executable, str(ROOT / "src" / "ada_llm" / "data" / "prepare_multiclinsum.py"), str(zip_path), str(xlsx_path)],
                   cwd=ROOT, check=True)
    return xlsx_path


def mlflow_run_context(mlflow, run_id_file: Path, name: str, tags: dict):
    run_id = run_id_file.read_text(encoding="utf-8").strip() if run_id_file.is_file() else None
    nested = {"nested": True} if mlflow.active_run() is not None else {}
    if run_id:
        return mlflow.start_run(run_id=run_id, **nested)
    return mlflow.start_run(run_name=name, tags=tags, **nested)


def run_trial(framework: str, model_id: str, trial_label: str, params: dict, framework_dir: Path,
              common: dict, parent_run_id: str, extra_config: dict | None = None) -> dict:
    """Executa/retoma um trial em subprocesso e devolve result.json."""
    import mlflow

    trial_dir = framework_dir / f"trial_{trial_label}"
    trial_dir.mkdir(parents=True, exist_ok=True)
    params = fixed_params(params)
    write_json(trial_dir / "hpo_meta.json", {
        "framework": framework, "model_id": model_id, "trial": str(trial_label),
        "created_at": time.time(), "params": params, "output_dir": str(trial_dir),
    })
    tags = {"framework": framework, "model_id": model_id, "mlflow.parentRunId": parent_run_id}
    run_id_file = trial_dir / "mlflow_run_id.txt"
    with mlflow_run_context(mlflow, run_id_file, f"{model_tag(model_id)}_{framework}_{trial_label}", tags) as run:
        run_id_file.write_text(run.info.run_id, encoding="utf-8")
        result_path = trial_dir / "result.json"
        if not result_path.exists():
            config = common | dict(
                model_id=model_id, params=params, output_dir=str(trial_dir), run_id=run.info.run_id,
                context_label=f"{model_tag(model_id)} / {framework} / trial {trial_label}",
            )
            if extra_config:
                config.update(extra_config)
            print(f"\n[{model_tag(model_id)}] [{framework}] trial {trial_label}: {params}", flush=True)
            if os.environ.get("HPO_COMPARATIVO_FAKE_WORKER") == "1":
                write_json(trial_dir / "trial_config.json", config)
                write_json(result_path, {"val_rouge_l": 0.5, "final_eval_loss": 1.0, "val_rouge_1": 0.4,
                                         "val_rouge_2": 0.2, "val_token_f1": 0.45, "val_exact_match": 0.0,
                                         "gen_tokens_per_second_mean": 20.0, "training_wall_seconds": 1.0})
                (trial_dir / "worker.log").write_text("worker simulado\n", encoding="utf-8")
                code = 0
            else:
                code = spawn_worker("train", config, trial_dir / "trial_config.json", trial_dir / "worker.log")
                if code and not result_path.exists():
                    print(f"Trial {trial_label} falhou; tentando retomar uma vez do checkpoint.", flush=True)
                    code = spawn_worker("train", config, trial_dir / "trial_config.json", trial_dir / "worker.log")
            if (trial_dir / "worker.log").is_file():
                mlflow.log_artifact(str(trial_dir / "worker.log"))
            if code and not result_path.exists():
                log_file = trial_dir / "worker.log"
                tail = ""
                if log_file.is_file():
                    lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
                    tail = "\n".join(lines[-25:])
                    print(f"\n----- fim do worker.log do trial {trial_label} -----\n{tail}\n-----", flush=True)
                raise RuntimeError(f"Trial {trial_label} falhou (código {code}); veja {log_file}\n{tail}")
        if not (trial_dir / "mlflow_artifacts.done").exists():
            ensure_trial_artifacts_logged(trial_dir)
        return json.loads(result_path.read_text(encoding="utf-8"))


def collect_rows(framework_dir: Path) -> list[dict]:
    rows = []
    for meta_path in sorted(framework_dir.glob("trial_*/hpo_meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        result_path = meta_path.parent / "result.json"
        row = dict(meta)
        row["status"] = "complete" if result_path.is_file() else "incomplete"
        if result_path.is_file():
            try:
                row["result"] = json.loads(result_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                row["status"] = "invalid_result"
        rows.append(row)
    rows.sort(key=lambda row: float(row.get("created_at") or 0))
    return rows


def summarize_framework(framework: str, model_id: str, framework_dir: Path, wall_seconds: float) -> dict:
    rows = collect_rows(framework_dir)
    complete = [row for row in rows if row.get("result") and math.isfinite(float(row["result"].get("val_rouge_l", math.nan)))]
    best = max(complete, key=lambda row: float(row["result"]["val_rouge_l"])) if complete else None
    curve, running = [], -math.inf
    for row in rows:
        result = row.get("result") or {}
        value = result.get("val_rouge_l")
        if value is not None and math.isfinite(float(value)):
            running = max(running, float(value))
        curve.append(running if running > -math.inf else None)
    return {
        "framework": framework, "model_id": model_id, "modelo": model_tag(model_id),
        "trials": len(rows), "completos": len(complete), "incompletos": len(rows) - len(complete),
        "best_trial": best.get("trial") if best else None,
        "best_val_rouge_l": float(best["result"]["val_rouge_l"]) if best else None,
        "best_final_eval_loss": float(best["result"]["final_eval_loss"]) if best else None,
        "best_params": best.get("params") if best else None,
        "best_output_dir": best.get("output_dir") if best else None,
        "wall_seconds": wall_seconds, "curva_melhor_rouge_l": curve,
    }


def write_trials_csv(rows: list[dict], path: Path) -> None:
    param_keys = sorted({key for row in rows for key in (row.get("params") or {})})
    metric_keys = sorted({key for row in rows for key in (row.get("result") or {})})
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["trial", "status"] + param_keys + metric_keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({"trial": row.get("trial"), "status": row.get("status"),
                             **(row.get("params") or {}), **(row.get("result") or {})})


def test_best(summary: dict, common: dict, framework_run_id: str, skip_test: bool) -> dict:
    if skip_test or not summary.get("best_output_dir"):
        return summary
    test_dir = Path(summary["best_output_dir"])
    test_result = test_dir / "teste_result.json"
    if not test_result.exists():
        config = common | dict(model_id=summary["model_id"], adapter_dir=str(test_dir / "adapter"),
                               output_dir=str(test_dir), run_id=framework_run_id,
                               context_label=f"{model_tag(summary['model_id'])} / {summary['framework']} / teste")
        code = spawn_worker("test", config, test_dir / "test_config.json", test_dir / "test_worker.log")
        if code:
            print(f"Avaliação de teste falhou; tentando retomar do cache de geração.")
            code = spawn_worker("test", config, test_dir / "test_config.json", test_dir / "test_worker.log")
        if code:
            print(f"Aviso: avaliação de teste falhou; veja {test_dir / 'test_worker.log'}")
    if test_result.exists():
        summary.update({f"test_{k}": v for k, v in json.loads(test_result.read_text(encoding="utf-8")).items()})
    return summary


def finalize_framework(framework: str, model_id: str, framework_dir: Path, common: dict,
                       framework_run, wall_seconds: float, skip_test: bool) -> dict:
    import mlflow

    rows = collect_rows(framework_dir)
    if rows:
        write_trials_csv(rows, framework_dir / "trials.csv")
        mlflow.log_artifact(str(framework_dir / "trials.csv"))
    summary = summarize_framework(framework, model_id, framework_dir, wall_seconds)
    summary = test_best(summary, common, framework_run.info.run_id, skip_test)
    write_json(framework_dir / "summary.json", summary)
    mlflow.log_artifact(str(framework_dir / "summary.json"))
    mlflow.log_metrics({k: v for k, v in summary.items()
                        if isinstance(v, (int, float)) and not isinstance(v, bool) and v is not None})
    return summary


def run_optuna(model_id: str, args, framework_dir: Path, common: dict, parent_run_id: str) -> None:
    optuna = import_optuna()
    from tqdm.auto import tqdm

    study_name = f"{args.nome}-{model_tag(model_id)}-optuna"
    sampler = optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=min(5, args.n_trials))
    study = optuna.create_study(study_name=study_name, storage=common["storage"], direction="maximize",
                                load_if_exists=True, sampler=sampler, pruner=optuna.pruners.NopPruner())
    if not study.trials:
        study.enqueue_trial(BASELINE)

    def objective(trial):
        params = suggest_params(trial)
        extra = {"study_name": study_name, "trial_id": trial._trial_id}
        result = run_trial("optuna", model_id, f"{trial.number:04d}", params, framework_dir,
                           common, parent_run_id, extra)
        trial.set_user_attr("final_eval_loss", result["final_eval_loss"])
        for key, value in numeric_metrics(result).items():
            trial.set_user_attr(key, value)
        return float(result["val_rouge_l"])

    states = optuna.trial.TrialState
    for frozen in [t for t in study.trials if t.state == states.RUNNING]:
        trial = optuna.trial.Trial(study, frozen._trial_id)
        try:
            study.tell(trial, objective(trial))
        except Exception as error:
            print(f"Trial Optuna interrompido {frozen.number} falhou na retomada: {error}")
            study.tell(trial, state=states.FAIL)

    finished = sum(t.state.is_finished() for t in study.trials)
    with tqdm(total=args.n_trials, initial=finished, desc=f"{model_tag(model_id)} optuna", unit="trial") as bar:
        while sum(t.state.is_finished() for t in study.trials) < args.n_trials:
            trial = study.ask()
            try:
                value = objective(trial)
            except Exception as error:
                print(f"Trial Optuna {trial.number} falhou: {error}")
                study.tell(trial, state=states.FAIL)
            else:
                study.tell(trial, value)
            done = sum(t.state.is_finished() for t in study.trials)
            bar.update(done - bar.n)
            complete = [t for t in study.trials if t.state == states.COMPLETE]
            if complete:
                bar.set_postfix(best=f"{max(t.value for t in complete):.4f}")


def run_hyperopt(model_id: str, args, framework_dir: Path, common: dict, parent_run_id: str) -> None:
    try:
        import hyperopt
        from hyperopt import hp
    except ImportError as error:
        raise ImportError("Instale as dependências com: pip install -r requirements.txt") from error
    import numpy as np
    from tqdm.auto import tqdm

    low, high = SEARCH_SPACE["learning_rate"]["low"], SEARCH_SPACE["learning_rate"]["high"]
    space = {
        "num_train_epochs": hp.choice("num_train_epochs", SEARCH_SPACE["num_train_epochs"]),
        "learning_rate": hp.loguniform("learning_rate", math.log(low), math.log(high)),
        "warmup_ratio": hp.choice("warmup_ratio", SEARCH_SPACE["warmup_ratio"]),
    }
    trials_file = framework_dir / "hyperopt_trials.pkl"
    trials = pickle.loads(trials_file.read_bytes()) if trials_file.is_file() else hyperopt.Trials()
    rng = np.random.default_rng(args.seed)

    def objective(params):
        index = max(0, len(trials.trials) - 1)  # o documento do trial atual já entrou em trials.trials
        params = dict(params)
        params["num_train_epochs"] = int(params["num_train_epochs"])
        params["learning_rate"] = float(params["learning_rate"])
        params["warmup_ratio"] = float(params["warmup_ratio"])
        try:
            result = run_trial("hyperopt", model_id, f"{index:04d}", params, framework_dir, common, parent_run_id)
        except Exception as error:
            return {"status": hyperopt.STATUS_FAIL, "exception": str(error)}
        return {"loss": -float(result["val_rouge_l"]), "status": hyperopt.STATUS_OK,
                "metrics": numeric_metrics(result), "params": params}

    with tqdm(total=args.n_trials, initial=len(trials.trials), desc=f"{model_tag(model_id)} hyperopt", unit="trial") as bar:
        while len(trials.trials) < args.n_trials:
            before = len(trials.trials)
            hyperopt.fmin(objective, space=space, algo=hyperopt.tpe.suggest, trials=trials,
                          max_evals=before + 1, rstate=rng, show_progressbar=False, verbose=False)
            trials_file.write_bytes(pickle.dumps(trials))
            bar.update(len(trials.trials) - bar.n)
            losses = [t.get("result", {}).get("loss") for t in trials.trials if t.get("result", {}).get("status") == hyperopt.STATUS_OK]
            if losses:
                bar.set_postfix(best=f"{-min(losses):.4f}")


def ray_trainable(config: dict) -> dict:
    from ray import tune

    static = json.loads(config["_static_json"])
    params = {
        "num_train_epochs": int(config["num_train_epochs"]),
        "learning_rate": float(config["learning_rate"]),
        "warmup_ratio": float(config["warmup_ratio"]),
    }
    try:
        trial_id = tune.get_context().get_trial_id()
    except Exception:
        trial_id = str(int(time.time() * 1000))
    result = run_trial("ray", static["model_id"], trial_id, params, Path(static["framework_dir"]),
                       static["common"], static["parent_run_id"])
    return numeric_metrics(result)


def run_ray(model_id: str, args, framework_dir: Path, common: dict, parent_run_id: str) -> None:
    try:
        import ray
        import ray.train
        from ray import tune
    except ImportError as error:
        raise ImportError("Instale as dependências com: pip install -r requirements.txt") from error
    from tqdm.auto import tqdm
    import threading

    low, high = SEARCH_SPACE["learning_rate"]["low"], SEARCH_SPACE["learning_rate"]["high"]
    static = {"model_id": model_id, "framework_dir": str(framework_dir), "common": common,
              "parent_run_id": parent_run_id}
    param_space = {
        "num_train_epochs": tune.choice(SEARCH_SPACE["num_train_epochs"]),
        "learning_rate": tune.loguniform(low, high),
        "warmup_ratio": tune.choice(SEARCH_SPACE["warmup_ratio"]),
        "_static_json": json.dumps(static),
    }
    if not ray.is_initialized():
        pythonpath = os.pathsep.join((str(SRC), str(ROOT)))
        # py_modules envia o pacote ada_llm aos workers do Ray; só PYTHONPATH
        # não basta no Windows (ModuleNotFoundError: ada_llm nos trials).
        ray.init(include_dashboard=False, log_to_driver=False, ignore_reinit_error=True,
                 runtime_env={"py_modules": [str(SRC / "ada_llm")],
                              "env_vars": {"PYTHONPATH": pythonpath, **offline_env()}})
    storage_root = framework_dir / "ray_results"
    storage_root.mkdir(parents=True, exist_ok=True)
    experiment_name = f"{args.nome}-{model_tag(model_id)}-ray"
    experiment_dir = storage_root / experiment_name
    def completed_results() -> int:
        return len(list(framework_dir.glob("trial_*/result.json")))

    stop_progress = threading.Event()
    progress = tqdm(total=args.n_trials, initial=min(completed_results(), args.n_trials),
                    desc=f"{model_tag(model_id)} ray", unit="trial")

    def poll_progress() -> None:
        while not stop_progress.wait(10):
            done = min(completed_results(), args.n_trials)
            if done > progress.n:
                progress.update(done - progress.n)

    progress_thread = threading.Thread(target=poll_progress, daemon=True)
    progress_thread.start()
    try:
        if experiment_dir.is_dir() and any(experiment_dir.iterdir()):
            try:
                tuner = tune.Tuner.restore(str(experiment_dir), trainable=ray_trainable,
                                           resume_unfinished=True, restart_errored=True)
            except Exception as error:
                print(f"Aviso: não foi possível restaurar o experimento Ray ({error}); criando novo.")
                tuner = None
        else:
            tuner = None
        if tuner is None:
            tuner = tune.Tuner(
                ray_trainable,
                param_space=param_space,
                tune_config=tune.TuneConfig(metric="val_rouge_l", mode="max",
                                            num_samples=args.n_trials, max_concurrent_trials=1),
                run_config=tune.RunConfig(name=experiment_name, storage_path=str(storage_root), verbose=0),
            )
        tuner.fit()
        done = min(completed_results(), args.n_trials)
        if done > progress.n:
            progress.update(done - progress.n)
    finally:
        stop_progress.set()
        progress_thread.join(timeout=2)
        progress.close()


def write_comparison(summaries: list[dict], output: Path) -> None:
    write_json(output / "comparacao_frameworks.json", summaries)
    keys = sorted({key for row in summaries for key in row if key not in {"best_params", "curva_melhor_rouge_l"}})
    with (output / "comparacao_frameworks.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys + ["best_params"], extrasaction="ignore")
        writer.writeheader()
        for row in summaries:
            writer.writerow(row | {"best_params": json.dumps(row.get("best_params"), ensure_ascii=False)})
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    for row in summaries:
        curve = row.get("curva_melhor_rouge_l") or []
        label = f"{row['modelo']} / {row['framework']}"
        ax.plot(range(1, len(curve) + 1), [math.nan if v is None else v for v in curve], marker="o", label=label)
    ax.set(xlabel="trial", ylabel="melhor ROUGE-L validação", title="Optuna × Hyperopt × Ray Tune")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "comparacao_frameworks.png", dpi=130)
    plt.close(fig)

    latency_rows = [row for row in summaries if row.get("test_gen_tokens_per_second_mean") is not None]
    if latency_rows:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        labels = [f"{row['modelo']}\n{row['framework']}" for row in latency_rows]
        values = [row["test_gen_tokens_per_second_mean"] for row in latency_rows]
        ax.bar(labels, values, color="#2563eb")
        ax.set(ylabel="tokens/s médio no teste", title="Velocidade de geração por modelo e framework")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(output / "tokens_por_segundo.png", dpi=130)
        plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nome", default="cmp-frameworks-mcs2", help="Nome da saída em ./saida/<nome>.")
    parser.add_argument("--dataset", type=Path, help="XLSX já preparado. Padrão: baixar em ./dados_multiclinsum2.")
    parser.add_argument("--data-dir", type=Path, default=PACKAGE_DIR / "dados_multiclinsum2")
    parser.add_argument("--output-root", type=Path, default=PACKAGE_DIR / "saida")
    parser.add_argument("--frameworks", default=",".join(FRAMEWORKS))
    parser.add_argument("--model-ids", default=DEFAULT_MODELS)
    parser.add_argument("--n-trials", type=int, default=12, help="Trials por framework e por modelo.")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--rouge-samples", type=int, default=64)
    parser.add_argument("--test-samples", type=int, default=200)
    parser.add_argument("--eval-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--experiment-name", default="ada-comparacao-frameworks")
    parser.add_argument("--tracking-uri", help="Padrão: SQLite em ./saida/<nome>/mlflow.db.")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--gpu", help="Índice da GPU (CUDA_VISIBLE_DEVICES).")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--offline", action="store_true",
                        help="Padrão: sem internet, só modelos no cache do Hugging Face e dataset local.")
    parser.add_argument("--online", action="store_true",
                        help="Permite baixar modelos, dataset e pacotes (desliga o modo offline).")
    args = parser.parse_args(argv)
    if not NOME_VALIDO.match(args.nome):
        parser.error("--nome deve ter só letras, números, ponto, hífen ou sublinhado.")
    args.framework_list = [x.strip() for x in args.frameworks.split(",") if x.strip()]
    unknown = sorted(set(args.framework_list) - set(FRAMEWORKS))
    if unknown or not args.framework_list:
        parser.error(f"Frameworks inválidos: {unknown or 'vazio'}. Use {','.join(FRAMEWORKS)}.")
    args.model_list = [x.strip() for x in args.model_ids.split(",") if x.strip()]
    if not args.model_list:
        parser.error("--model-ids vazio.")
    if args.n_trials < 1 or args.max_length < 1 or args.rouge_samples < 1 or args.test_samples < 1:
        parser.error("n-trials, max-length, rouge-samples e test-samples devem ser positivos.")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if args.online:
        for key in OFFLINE_ENV:
            os.environ.pop(key, None)
    else:
        os.environ.update(OFFLINE_ENV)
    dataset = args.dataset.expanduser().resolve() if args.dataset else ensure_dataset(args.data_dir.expanduser().resolve())
    output = (args.output_root / args.nome).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    train, val, test = load_splits(dataset, args.eval_ratio, args.test_ratio, args.split_seed)
    spec = {
        "dataset": str(dataset), "frameworks": args.framework_list, "model_ids": args.model_list,
        "n_trials_por_framework_modelo": args.n_trials, "max_length": args.max_length,
        "split": {"treino": len(train), "validacao": len(val), "teste": len(test)},
        "search_space": SEARCH_SPACE, "objective": "maximize val_rouge_l",
        "latency_metrics": ["ttft_seconds", "ttlt_seconds", "tpot_seconds", "tokens_per_second"],
        "output_dir": str(output),
    }
    if args.dry_run:
        print(json.dumps(spec, ensure_ascii=False, indent=2))
        return

    import mlflow
    from ada_llm.tracking.mlflow_tracking import configure_tracking

    write_json(output / "comparativo_config.json", spec)
    tracking_uri, _ = configure_tracking(output, args.experiment_name, args.tracking_uri)
    storage = f"sqlite:///{output / 'optuna-comparativo.db'}"
    common = dict(dataset=str(dataset), eval_ratio=args.eval_ratio, test_ratio=args.test_ratio,
                  split_seed=args.split_seed, seed=args.seed, max_length=args.max_length,
                  max_new_tokens=args.max_new_tokens, rouge_samples=args.rouge_samples,
                  test_samples=args.test_samples, pruner="none", storage=storage, tracking_uri=tracking_uri)
    parent_file = output / "mlflow_run_id.txt"
    summaries = []
    with mlflow_run_context(mlflow, parent_file, args.nome, {"comparacao": "optuna_hyperopt_ray"}) as parent:
        parent_file.write_text(parent.info.run_id, encoding="utf-8")
        mlflow.log_dict(spec, "comparativo_config.json")
        mlflow.log_artifact(str(dataset), artifact_path="dataset")
        for model_id in args.model_list:
            for framework in args.framework_list:
                model_dir = output / model_tag(model_id)
                framework_dir = model_dir / framework
                framework_dir.mkdir(parents=True, exist_ok=True)
                run_file = framework_dir / "mlflow_run_id.txt"
                tags = {"framework": framework, "model_id": model_id, "mlflow.parentRunId": parent.info.run_id}
                started = time.perf_counter()
                with mlflow_run_context(mlflow, run_file, f"{model_tag(model_id)}_{framework}", tags) as framework_run:
                    run_file.write_text(framework_run.info.run_id, encoding="utf-8")
                    print(f"\n===== modelo={model_id} framework={framework} =====", flush=True)
                    try:
                        if framework == "optuna":
                            run_optuna(model_id, args, framework_dir, common, framework_run.info.run_id)
                        elif framework == "hyperopt":
                            run_hyperopt(model_id, args, framework_dir, common, framework_run.info.run_id)
                        else:
                            run_ray(model_id, args, framework_dir, common, framework_run.info.run_id)
                        summary = finalize_framework(framework, model_id, framework_dir, common, framework_run,
                                                     time.perf_counter() - started, args.skip_test)
                    except Exception as error:
                        summary = summarize_framework(framework, model_id, framework_dir, time.perf_counter() - started)
                        summary["error"] = str(error)[:1000]
                        write_json(framework_dir / "summary.json", summary)
                        print(f"ERRO: {framework}/{model_id}: {error}", flush=True)
                    summaries.append(summary)
        write_comparison(summaries, output)
        for name in ("comparacao_frameworks.json", "comparacao_frameworks.csv", "comparacao_frameworks.png",
                     "tokens_por_segundo.png"):
            path = output / name
            if path.is_file():
                mlflow.log_artifact(str(path))
    print(f"\nComparativo gravado em {output}")
    print(f"MLflow: mlflow ui --backend-store-uri sqlite:///{output / 'mlflow.db'}")


if __name__ == "__main__":
    main()
