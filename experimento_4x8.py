#!/usr/bin/env python3
"""Experimento 4x8: Qwen3.5 4B contra Qwen3.5 9B com a mesma busca Optuna + MLflow.

Uso:
    python experimento_4x8.py --dry-run
    python experimento_4x8.py --n-trials 12
    python experimento_4x8.py --only-report          # refaz só a comparação

Cada modelo ganha o seu próprio estudo no optuna.py, com a mesma semente, o mesmo
espaço de busca, os mesmos dados e o mesmo objetivo (final_eval_loss). Depois,
o relatório compara a qualidade (perda), o custo (tempo e VRAM) e o comportamento
do Optuna (em que tentativa cada estudo achou o seu melhor resultado).

    Experiment4x8
      ├─ StudyRunner      roda optuna.py para cada modelo (retoma se já houver tentativas)
      ├─ StudyReader      lê optuna.db + result.json de cada tentativa -> TrialRecord
      ├─ ModelSummary     resume as tentativas de um modelo
      └─ ComparisonReport grava CSV, JSON, Markdown e gráficos e registra no MLflow
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, field
import importlib.util
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "saida" / "exp4x8"


def load_hpo():
    """Carrega optuna.py pelo caminho, sem esconder o pacote optuna instalado."""
    spec = importlib.util.spec_from_file_location("ada_hpo_exp4x8", ROOT / "optuna.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ======================================================================
# Configuração
# ======================================================================

@dataclass(frozen=True)
class ModelCandidate:
    label: str
    model_id: str

    def study_name(self) -> str:
        return f"exp4x8-{self.label}"


CANDIDATES = (
    ModelCandidate("qwen35-4b", "unsloth/Qwen3.5-4B"),
    ModelCandidate("qwen35-9b", "unsloth/Qwen3.5-9B"),
)


@dataclass(frozen=True)
class ExperimentSettings:
    n_trials: int = 12
    seed: int = 42
    output_dir: Path = DEFAULT_OUTPUT
    experiment_name: str = "ada-exp-4x8"
    extended: bool = False
    candidates: tuple[ModelCandidate, ...] = CANDIDATES

    @property
    def storage(self) -> str:
        return f"sqlite:///{self.output_dir.resolve() / 'optuna.db'}"

    @property
    def report_dir(self) -> Path:
        return self.output_dir.resolve() / "comparacao"


# ======================================================================
# Execução dos estudos
# ======================================================================

class StudyRunner:
    """Roda o optuna.py para um modelo até o estudo ter n_trials tentativas."""

    def __init__(self, hpo, settings: ExperimentSettings):
        self.hpo = hpo
        self.settings = settings

    def existing_trials(self, candidate: ModelCandidate) -> int:
        optuna = self.hpo.import_optuna()
        if not (self.settings.output_dir.resolve() / "optuna.db").is_file():
            return 0
        try:
            return len(optuna.load_study(study_name=candidate.study_name(), storage=self.settings.storage).trials)
        except KeyError:
            return 0

    def arguments(self, candidate: ModelCandidate, n_trials: int) -> list[str]:
        argv = ["--model-id", candidate.model_id, "--study-name", candidate.study_name(),
                "--n-trials", str(n_trials), "--seed", str(self.settings.seed),
                "--output-dir", str(self.settings.output_dir.resolve()),
                "--experiment-name", self.settings.experiment_name]
        return argv + (["--extended"] if self.settings.extended else [])

    def run(self, candidate: ModelCandidate) -> None:
        remaining = self.settings.n_trials - self.existing_trials(candidate)
        if remaining <= 0:
            print(f"[{candidate.label}] estudo já tem {self.settings.n_trials} tentativas; pulando.")
            return
        print(f"[{candidate.label}] {candidate.model_id}: {remaining} tentativa(s) nova(s).")
        self.hpo.main(self.arguments(candidate, remaining))


# ======================================================================
# Leitura e resumo
# ======================================================================

@dataclass(frozen=True)
class TrialRecord:
    model: str
    trial: int
    state: str
    final_eval_loss: float | None
    training_minutes: float | None
    peak_vram_gib: float | None
    num_train_epochs: int | None
    learning_rate: float | None
    warmup_ratio: float | None


class StudyReader:
    """Transforma um estudo do Optuna em uma lista de TrialRecord."""

    def __init__(self, optuna, settings: ExperimentSettings):
        self.optuna = optuna
        self.settings = settings

    def read(self, candidate: ModelCandidate) -> list[TrialRecord]:
        try:
            study = self.optuna.load_study(study_name=candidate.study_name(), storage=self.settings.storage)
        except KeyError:
            return []
        return [self._record(candidate, trial) for trial in study.trials]

    @staticmethod
    def _record(candidate, trial) -> TrialRecord:
        result_path = Path(trial.user_attrs.get("output_dir", "")) / "result.json"
        result = json.loads(result_path.read_text()) if result_path.is_file() else {}
        seconds = result.get("training_wall_seconds")
        return TrialRecord(
            model=candidate.label, trial=trial.number, state=trial.state.name,
            final_eval_loss=trial.value,
            training_minutes=seconds / 60 if seconds is not None else None,
            peak_vram_gib=result.get("peak_vram_gib"),
            num_train_epochs=trial.params.get("num_train_epochs"),
            learning_rate=trial.params.get("learning_rate"),
            warmup_ratio=trial.params.get("warmup_ratio"),
        )


@dataclass(frozen=True)
class ModelSummary:
    model: str
    model_id: str
    completed: int
    failed: int
    best_loss: float | None = None
    best_trial: int | None = None
    best_params: dict = field(default_factory=dict)
    median_loss: float | None = None
    best_found_at: int | None = None      # posição da tentativa vencedora: mostra quando o Optuna achou o melhor
    mean_minutes_per_trial: float | None = None
    minutes_per_epoch: float | None = None
    total_gpu_hours: float | None = None
    max_peak_vram_gib: float | None = None

    @classmethod
    def from_records(cls, candidate: ModelCandidate, records: list[TrialRecord]) -> ModelSummary:
        done = [r for r in records if r.state == "COMPLETE" and r.final_eval_loss is not None]
        failed = sum(r.state == "FAIL" for r in records)
        if not done:
            return cls(candidate.label, candidate.model_id, 0, failed)
        best = min(done, key=lambda r: r.final_eval_loss)
        timed = [r for r in done if r.training_minutes is not None]
        vram = [r.peak_vram_gib for r in done if r.peak_vram_gib is not None]
        return cls(
            model=candidate.label, model_id=candidate.model_id, completed=len(done), failed=failed,
            best_loss=best.final_eval_loss, best_trial=best.trial,
            best_params={"num_train_epochs": best.num_train_epochs, "learning_rate": best.learning_rate,
                         "warmup_ratio": best.warmup_ratio},
            median_loss=statistics.median(r.final_eval_loss for r in done),
            best_found_at=[r.trial for r in sorted(done, key=lambda r: r.trial)].index(best.trial) + 1,
            mean_minutes_per_trial=statistics.fmean(r.training_minutes for r in timed) if timed else None,
            minutes_per_epoch=(sum(r.training_minutes for r in timed) / sum(r.num_train_epochs for r in timed))
            if timed else None,
            total_gpu_hours=sum(r.training_minutes for r in timed) / 60 if timed else None,
            max_peak_vram_gib=max(vram) if vram else None,
        )


# ======================================================================
# Relatório
# ======================================================================

class ComparisonReport:
    """Grava a comparação em disco e no MLflow."""

    def __init__(self, settings: ExperimentSettings):
        self.out = settings.report_dir
        self.settings = settings

    def write(self, records: list[TrialRecord], summaries: list[ModelSummary]) -> list[Path]:
        self.out.mkdir(parents=True, exist_ok=True)
        paths = [self._csv(records), self._json(summaries), self._markdown(summaries)]
        return paths + self._plots(records)

    def _csv(self, records) -> Path:
        path = self.out / "tentativas.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(TrialRecord.__dataclass_fields__))
            writer.writeheader()
            writer.writerows(asdict(r) for r in records)
        return path

    def _json(self, summaries) -> Path:
        path = self.out / "resumo.json"
        path.write_text(json.dumps([asdict(s) for s in summaries], ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def _markdown(self, summaries) -> Path:
        fmt = lambda v, spec: "—" if v is None else format(v, spec)
        rows = [
            ("Tentativas concluídas / com falha", lambda s: f"{s.completed} / {s.failed}"),
            ("Melhor perda de validação", lambda s: fmt(s.best_loss, ".4f")),
            ("Mediana da perda", lambda s: fmt(s.median_loss, ".4f")),
            ("Melhor tentativa (achada na n-ésima)", lambda s: f"{s.best_trial} ({s.best_found_at}ª)" if s.best_trial is not None else "—"),
            ("Épocas / learning rate / aquecimento", lambda s: "—" if not s.best_params else
             f"{s.best_params['num_train_epochs']} / {s.best_params['learning_rate']:.2e} / {s.best_params['warmup_ratio']}"),
            ("Minutos por tentativa (média)", lambda s: fmt(s.mean_minutes_per_trial, ".1f")),
            ("Minutos por época", lambda s: fmt(s.minutes_per_epoch, ".1f")),
            ("Horas de GPU no estudo", lambda s: fmt(s.total_gpu_hours, ".2f")),
            ("Pico de VRAM (GiB)", lambda s: fmt(s.max_peak_vram_gib, ".1f")),
        ]
        lines = ["| Métrica | " + " | ".join(s.model_id for s in summaries) + " |",
                 "| --- |" + " --- |" * len(summaries)]
        lines += [f"| {name} | " + " | ".join(get(s) for s in summaries) + " |" for name, get in rows]
        path = self.out / "resumo.md"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def _plots(self, records) -> list[Path]:
        try:
            import plotly.graph_objects as go
        except ImportError:
            print("Aviso: plotly ausente; gráficos não gerados.")
            return []
        done = [r for r in records if r.state == "COMPLETE" and r.final_eval_loss is not None]
        history, cost = go.Figure(), go.Figure()
        for model in sorted({r.model for r in done}):
            rows = sorted((r for r in done if r.model == model), key=lambda r: r.trial)
            best, running = [], float("inf")
            for r in rows:
                running = min(running, r.final_eval_loss)
                best.append(running)
            history.add_scatter(x=[r.trial for r in rows], y=[r.final_eval_loss for r in rows], mode="markers", name=f"{model}: tentativa")
            history.add_scatter(x=[r.trial for r in rows], y=best, mode="lines", name=f"{model}: melhor até aqui")
            cost.add_scatter(x=[r.training_minutes for r in rows], y=[r.final_eval_loss for r in rows], mode="markers",
                             name=model, text=[f"tentativa {r.trial}, {r.num_train_epochs} época(s)" for r in rows])
        history.update_layout(title="Como o Optuna avançou em cada modelo", xaxis_title="Tentativa", yaxis_title="Perda de validação final")
        cost.update_layout(title="Qualidade contra custo", xaxis_title="Minutos de treino", yaxis_title="Perda de validação final")
        paths = []
        for name, figure in (("historico_otimizacao", history), ("perda_vs_tempo", cost)):
            path = self.out / f"{name}.html"
            figure.write_html(str(path), include_plotlyjs=True)
            paths.append(path)
        return paths

    def log_to_mlflow(self, mlflow, summaries, paths) -> None:
        with mlflow.start_run(run_name="exp4x8-comparacao"):
            for s in summaries:
                metrics = {k: v for k, v in asdict(s).items() if isinstance(v, (int, float)) and v is not None}
                mlflow.log_metrics({f"{s.model}.{k}": v for k, v in metrics.items()})
            for path in paths:
                mlflow.log_artifact(str(path), artifact_path="comparacao")


# ======================================================================
# Orquestração
# ======================================================================

class Experiment4x8:
    def __init__(self, settings: ExperimentSettings, hpo=None):
        self.settings = settings
        self.hpo = hpo or load_hpo()

    def run_studies(self) -> None:
        runner = StudyRunner(self.hpo, self.settings)
        for candidate in self.settings.candidates:  # um modelo por vez: uma GPU
            runner.run(candidate)

    def report(self) -> list[ModelSummary]:
        optuna = self.hpo.import_optuna()
        import mlflow
        reader = StudyReader(optuna, self.settings)
        records, summaries = [], []
        for candidate in self.settings.candidates:
            rows = reader.read(candidate)
            records += rows
            summaries.append(ModelSummary.from_records(candidate, rows))
        report = ComparisonReport(self.settings)
        paths = report.write(records, summaries)
        self.hpo.configure_tracking(self.settings.output_dir.resolve(), self.settings.experiment_name, None)
        report.log_to_mlflow(mlflow, summaries, paths)
        print((self.settings.report_dir / "resumo.md").read_text(encoding="utf-8"))
        print(f"Comparação: {self.settings.report_dir}")
        return summaries


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-trials", type=int, default=12, help="Total de tentativas POR MODELO.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--experiment-name", default="ada-exp-4x8")
    parser.add_argument("--extended", action="store_true", help="Também varia weight_decay e lr_scheduler_type.")
    parser.add_argument("--only-report", action="store_true", help="Não treina; só refaz a comparação.")
    parser.add_argument("--dry-run", action="store_true", help="Mostra o plano sem treinar.")
    args = parser.parse_args(argv)
    if args.n_trials < 1:
        parser.error("n-trials deve ser positivo.")
    settings = ExperimentSettings(n_trials=args.n_trials, seed=args.seed, output_dir=args.output_dir,
                                  experiment_name=args.experiment_name, extended=args.extended)
    experiment = Experiment4x8(settings)
    if args.dry_run:
        runner = StudyRunner(experiment.hpo, settings)
        plan = [{"modelo": c.model_id, "estudo": c.study_name(),
                 "comando": "python optuna.py " + " ".join(runner.arguments(c, settings.n_trials))}
                for c in settings.candidates]
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    if not args.only_report:
        experiment.run_studies()
    experiment.report()


if __name__ == "__main__":
    main()
