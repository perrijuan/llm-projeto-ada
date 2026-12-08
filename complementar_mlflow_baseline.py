#!/usr/bin/env python3
"""Complementa a run baseline-mcs2 com dataset e artefatos de benchmark."""

from pathlib import Path

from finetune_baseline import BaselineConfig, log_benchmark_artifacts
from mlflow_tracking import configure_tracking

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "saida" / "baseline-mcs2"
DATASET = ROOT / "dataset" / "multiclinsum2.xlsx"


def main() -> None:
    run_id_file = OUT / "mlflow_run_id.txt"
    if not (OUT / "adapter_config.json").is_file() or not run_id_file.is_file():
        print("baseline-mcs2 ainda não terminou; nada a complementar")
        return

    import mlflow

    tracking_uri, _ = configure_tracking(OUT, "ada-baseline", None)
    mlflow.set_tracking_uri(tracking_uri)
    run_id = run_id_file.read_text(encoding="utf-8").strip()
    with mlflow.start_run(run_id=run_id):
        mlflow.log_artifact(str(DATASET), artifact_path="dataset")
    config = BaselineConfig(dataset=DATASET, nome="baseline-mcs2", max_length=2048)
    log_benchmark_artifacts(config)
    print(f"complemento MLflow registrado na run {run_id}")


if __name__ == "__main__":
    main()
