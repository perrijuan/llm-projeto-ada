#!/usr/bin/env python3
"""Complementa a run baseline-mcs2 com dataset e artefatos de benchmark."""

from pathlib import Path

from ada_llm.training.finetune_baseline import BaselineConfig, log_benchmark_artifacts
from ada_llm.tracking.mlflow_tracking import configure_tracking

from ada_llm.paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
OUT = ROOT / "saida" / "baseline-mcs2"
DATASET = ROOT / "dataset" / "multiclinsum2.xlsx"


def write_loss_plot(run_id: str) -> Path | None:
    import sqlite3

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with sqlite3.connect(OUT / "mlflow.db") as connection:
        rows = connection.execute(
            "select key, step, value from metrics where run_uuid = ? and key in ('loss', 'eval_loss') order by step",
            (run_id,),
        ).fetchall()
    series = {"loss": {}, "eval_loss": {}}
    for key, step, value in rows:
        series[key][int(step)] = float(value)
    if not series["loss"] and not series["eval_loss"]:
        return None

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for key, label in (("loss", "loss treino"), ("eval_loss", "loss validação")):
        values = series[key]
        if values:
            steps = sorted(values)
            ax.plot(steps, [values[step] for step in steps], marker="o" if key == "eval_loss" else None,
                    linewidth=1.6, label=label)
    ax.set(xlabel="step", ylabel="entropia cruzada", title="baseline-mcs2: curva de loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output_dir = OUT / "plots"
    output_dir.mkdir(exist_ok=True)
    path = output_dir / "loss_curve.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main() -> None:
    run_id_file = OUT / "mlflow_run_id.txt"
    if not (OUT / "adapter_config.json").is_file() or not run_id_file.is_file():
        print("baseline-mcs2 ainda não terminou; nada a complementar")
        return

    import mlflow

    tracking_uri, _ = configure_tracking(OUT, "ada-baseline", None)
    mlflow.set_tracking_uri(tracking_uri)
    run_id = run_id_file.read_text(encoding="utf-8").strip()
    loss_plot = write_loss_plot(run_id)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_artifact(str(DATASET), artifact_path="dataset")
        if loss_plot is not None:
            mlflow.log_artifact(str(loss_plot), artifact_path="plots")
    config = BaselineConfig(dataset=DATASET, nome="baseline-mcs2", max_length=2048)
    log_benchmark_artifacts(config)
    print(f"complemento MLflow registrado na run {run_id}")


if __name__ == "__main__":
    main()
