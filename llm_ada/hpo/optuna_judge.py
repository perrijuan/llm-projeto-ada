"""Busca de hiperparâmetros QLoRA em que o objetivo é a nota do LLM as a Judge.

Uso:
    python -m llm_ada.hpo.optuna_judge --dry-run
    python -m llm_ada.hpo.optuna_judge --n-trials 12
    python -m llm_ada.hpo.optuna_judge --finish-pending

Arquitetura (cada classe tem uma responsabilidade):

    JudgeStudy ── ask() ──> JudgeObjective.evaluate(trial)
       │                       ├─ TrainingStep      (subprocesso: treina o QLoRA)
       │                       ├─ GenerationStep    (subprocesso: gera respostas)
       │                       └─ JudgeScorer       (Ollama: dá as notas -> JudgeResult)
       └── tell(trial, nota média)

Treino e geração rodam em subprocessos para liberar a VRAM ao terminar; o juiz
é descarregado do Ollama antes do próximo treino. Só um modelo ocupa a GPU por vez.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

from llm_ada.avaliacao.llm_judge import MODELO_JUIZ, OPCOES_DETERMINISTICAS, JudgeError, LLMJudge
from llm_ada.hpo import optuna as base
from llm_ada.hpo.mlflow_tracking import configure_tracking
from llm_ada.treino.train import EVAL_RATIO, MAX_LENGTH, PREVIEW_COUNT

OBJECTIVE = "llm_judge_mean"
MAX_NEW_TOKENS = 160  # igual ao eval.py
# eval.py usa as primeiras PREVIEW_COUNT + 300 perguntas da validação
# (EVAL_QUESTION_LIMIT). O HPO usa as últimas, para não otimizar no conjunto final.
EVAL_PY_RESERVED = PREVIEW_COUNT + 300


# ======================================================================
# Configuração
# ======================================================================

@dataclass(frozen=True)
class JudgeStudySettings:
    """Tudo o que define um estudo; vira a assinatura em study_config.json."""
    study_name: str = "qwen35-4b-judge"
    output_dir: Path = base.DEFAULT_OUTPUT
    experiment_name: str = "ada-qlora-optuna-judge"
    tracking_uri: str | None = None
    seed: int = 42
    n_trials: int = 12
    judge_model: str = MODELO_JUIZ
    judge_questions: int = 40
    tune_logging_steps: bool = False
    extended: bool = False

    @property
    def study_dir(self) -> Path:
        return self.output_dir.resolve() / self.study_name

    @property
    def storage(self) -> str:
        return f"sqlite:///{(self.output_dir.resolve() / 'optuna.db').as_posix()}"

    def signature(self) -> dict:
        spec = base.experiment_spec(self.seed, self.tune_logging_steps, self.extended)
        for path in (Path(__file__), base.ROOT / "llm_ada" / "avaliacao" / "llm_judge.py"):
            spec["fingerprints"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        spec.update(objective=OBJECTIVE, judge_model=self.judge_model, judge_options=OPCOES_DETERMINISTICAS,
                    judge_questions=self.judge_questions, max_new_tokens=MAX_NEW_TOKENS)
        return spec


def judge_question_indices(eval_len: int, n: int) -> list[int]:
    """As perguntas julgadas no HPO são as últimas n da validação."""
    start = max(0, eval_len - n)
    if start < min(EVAL_PY_RESERVED, eval_len):
        print(f"Aviso: a validação tem {eval_len} perguntas; as do HPO ({start}..{eval_len - 1}) "
              f"se sobrepõem às do eval.py (0..{EVAL_PY_RESERVED - 1}).")
    return list(range(start, eval_len))


# ======================================================================
# Passos do pipeline de um trial
# ======================================================================

class SubprocessStep:
    """Roda `python -m <módulo> <flag> trial_config.json` e grava o log do processo."""
    name = ""
    module = ""
    flag = ""

    def run(self, config_path: Path) -> None:
        log_path = config_path.parent / f"{self.name}.log"
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run([sys.executable, "-m", self.module, self.flag, str(config_path)],
                                    cwd=base.ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        if result.returncode:
            raise base.TrialExecutionError(f"Etapa '{self.name}' falhou. Consulte {log_path}")


class TrainingStep(SubprocessStep):
    """Treino QLoRA: reaproveita o worker do estudo por eval_loss (gera adapter/ e result.json)."""
    name, module, flag = "worker", "llm_ada.hpo.optuna", "--worker"

    @staticmethod
    def eval_loss(trial_dir: Path) -> float:
        return float(json.loads((trial_dir / "result.json").read_text())["final_eval_loss"])


class GenerationStep(SubprocessStep):
    """Gera predictions.jsonl com o adapter treinado (código abaixo roda no subprocesso)."""
    name, module, flag = "generate", "llm_ada.hpo.optuna_judge", "--generate"

    @staticmethod
    def run_in_worker(config_path: Path) -> None:
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        # Unsloth antes de torch/transformers.
        from llm_ada.modelo.qwen_core import FastLanguageModel, generate_answer
        import torch
        from transformers import set_seed
        from llm_ada.dados.data_clean import load_data

        output, seed = Path(config["output_dir"]), config["seed"]
        set_seed(seed)
        _, eval_data = load_data(base.DATASET_PATH, EVAL_RATIO, seed)
        questions = eval_data.select(judge_question_indices(len(eval_data), config["judge_questions"]))
        model, tokenizer = FastLanguageModel.from_pretrained(  # mesmo carregamento do eval.py
            model_name=str(output / "adapter"), max_seq_length=MAX_LENGTH, dtype=torch.bfloat16,
            load_in_4bit=True, load_in_16bit=False, full_finetuning=False, text_only=True,
        )
        FastLanguageModel.for_inference(model)
        model.eval()
        with (output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
            for example in questions:
                answer = generate_answer(model, tokenizer, example["Question"], max_new_tokens=MAX_NEW_TOKENS)
                stream.write(json.dumps({"question": example["Question"], "reference": example["Answer"],
                                         "prediction": answer}, ensure_ascii=False) + "\n")


# ======================================================================
# Avaliação com o LLM as a Judge
# ======================================================================

@dataclass(frozen=True)
class JudgeResult:
    """Resumo das notas de um trial. `mean` é o valor entregue ao Optuna."""
    mean: float
    std: float
    minimum: int
    n: int
    zeros: int

    @classmethod
    def from_scores(cls, scores: list[int]) -> JudgeResult:
        if not scores:
            raise JudgeError("Nenhuma resposta para julgar.")
        return cls(mean=statistics.fmean(scores), std=statistics.pstdev(scores),
                   minimum=min(scores), n=len(scores), zeros=sum(s == 0 for s in scores))

    def metrics(self) -> dict:
        return {f"llm_judge_{k}" if k != "mean" else OBJECTIVE: v for k, v in asdict(self).items()}


class JudgeScorer:
    """Aplica o LLMJudge (mesmo prompt do eval.py) a todas as respostas de um trial."""
    ARTIFACTS = ("predictions.jsonl", "judgments.jsonl", "judge_result.json")

    def __init__(self, judge: LLMJudge):
        self.judge = judge

    def score(self, trial_dir: Path) -> JudgeResult:
        lines = (trial_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
        scores = []
        try:
            with (trial_dir / "judgments.jsonl").open("w", encoding="utf-8") as stream:
                for row in rows:
                    verdict = self.judge.nota(row)  # JudgeError -> trial FAIL, nunca nota 0 falsa
                    scores.append(verdict["llm_score"])
                    stream.write(json.dumps({**row, **verdict}, ensure_ascii=False) + "\n")
        finally:
            self.judge.descarregar()  # libera a VRAM para o próximo treino
        result = JudgeResult.from_scores(scores)
        base.write_json(trial_dir / "judge_result.json", result.metrics())
        return result

    def log_to_mlflow(self, mlflow, trial_dir: Path, result: JudgeResult) -> None:
        mlflow.log_metrics(result.metrics())
        for name in self.ARTIFACTS:
            mlflow.log_artifact(str(trial_dir / name), artifact_path="judge")


# ======================================================================
# Objetivo: treino -> geração -> juiz
# ======================================================================

class JudgeObjective:
    """Avalia um conjunto de hiperparâmetros e devolve a nota média do juiz."""

    def __init__(self, settings: JudgeStudySettings, tracking_uri: str, mlflow,
                 trainer: TrainingStep, generator: GenerationStep, scorer: JudgeScorer):
        self.settings = settings
        self.tracking_uri = tracking_uri
        self.mlflow = mlflow
        self.trainer = trainer
        self.generator = generator
        self.scorer = scorer

    def evaluate(self, trial) -> float:
        params = base.suggest_params(trial, self.settings.tune_logging_steps, self.settings.extended)
        trial_dir = self.settings.study_dir / f"trial_{trial.number:04d}"
        trial_dir.mkdir(exist_ok=False)
        with self.mlflow.start_run(run_name=trial_dir.name, nested=True) as run:
            trial.set_user_attr("mlflow_run_id", run.info.run_id)
            trial.set_user_attr("output_dir", str(trial_dir))
            self.mlflow.set_tags({"optuna_trial": trial.number, "optuna_study": self.settings.study_name,
                                  "objective": OBJECTIVE})
            config_path = self._write_config(trial_dir, params, run.info.run_id)

            self.trainer.run(config_path)
            trial.set_user_attr("final_eval_loss", self.trainer.eval_loss(trial_dir))  # informativo

            self.generator.run(config_path)
            trial.set_user_attr("predictions_ready", True)  # permite julgar depois (--finish-pending)

            result = self.scorer.score(trial_dir)
            self.scorer.log_to_mlflow(self.mlflow, trial_dir, result)
            trial.set_user_attr("llm_judge_std", result.std)
            for name in ("worker.log", "generate.log"):
                self.mlflow.log_artifact(str(trial_dir / name))
            return result.mean

    def _write_config(self, trial_dir: Path, params: dict, run_id: str) -> Path:
        config = dict(params=params, seed=self.settings.seed, output_dir=str(trial_dir),
                      tracking_uri=self.tracking_uri, run_id=run_id, log_transformers_model=False,
                      judge_questions=self.settings.judge_questions)
        path = trial_dir / "trial_config.json"
        base.write_json(path, config)
        return path


# ======================================================================
# Estudo: loop ask-and-tell
# ======================================================================

class JudgeStudy:
    """Cria/retoma o estudo Optuna e conduz o ciclo ask -> evaluate -> tell."""

    def __init__(self, settings: JudgeStudySettings, optuna, objective: JudgeObjective):
        self.settings = settings
        self.optuna = optuna
        self.objective = objective
        self.study = optuna.create_study(
            study_name=settings.study_name, storage=settings.storage, load_if_exists=True,
            direction="maximize",  # nota maior = melhor
            sampler=optuna.samplers.TPESampler(seed=settings.seed, n_startup_trials=5),
        )
        if not self.study.trials:
            self.study.enqueue_trial(self._baseline())

    def run(self, n_trials: int) -> None:
        for _ in range(n_trials):
            trial = self.study.ask()                          # ASK: Optuna sugere parâmetros
            try:
                value = self.objective.evaluate(trial)
            except (base.TrialExecutionError, JudgeError) as error:
                print(f"Trial {trial.number} falhou: {error}")
                self.study.tell(trial, state=self.optuna.trial.TrialState.FAIL)
                continue
            self.study.tell(trial, value)                     # TELL: nota média do juiz
            print(f"Trial {trial.number}: {OBJECTIVE}={value:.3f} {trial.params}")

    def finish_pending(self) -> None:
        """Fecha trials RUNNING deixados por uma execução interrompida."""
        running = self.study.get_trials(deepcopy=False, states=(self.optuna.trial.TrialState.RUNNING,))
        scorer, mlflow = self.objective.scorer, self.objective.mlflow
        for frozen in running:
            trial_dir = Path(frozen.user_attrs.get("output_dir", ""))
            if not frozen.user_attrs.get("predictions_ready"):
                print(f"Trial {frozen.number} parou antes das respostas: FAIL.")
                self.study.tell(frozen.number, state=self.optuna.trial.TrialState.FAIL)
                continue
            try:
                with mlflow.start_run(run_id=frozen.user_attrs["mlflow_run_id"], nested=True):
                    result = scorer.score(trial_dir)
                    scorer.log_to_mlflow(mlflow, trial_dir, result)
            except JudgeError as error:
                print(f"Trial {frozen.number} continua pendente: {error}")
                continue
            self.study.tell(frozen.number, result.mean)
            print(f"Trial {frozen.number} julgado depois: {result.mean:.3f}")

    def export(self, mlflow) -> None:
        base.export_study(self.study, self.optuna, mlflow, self.settings.study_dir,
                          objective=OBJECTIVE, extra_attrs=("final_eval_loss", "llm_judge_std"))

    def _baseline(self) -> dict:
        baseline = dict(base.BASELINE)
        if self.settings.tune_logging_steps:
            baseline["logging_steps"] = 5
        if self.settings.extended:
            baseline.update(weight_decay=0.0, lr_scheduler_type="linear")
        return baseline


# ======================================================================
# CLI: monta os objetos e liga uns aos outros
# ======================================================================

def parse_args(argv=None):
    defaults = JudgeStudySettings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-trials", type=int, default=defaults.n_trials)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--study-name", default=defaults.study_name)
    parser.add_argument("--output-dir", type=Path, default=defaults.output_dir)
    parser.add_argument("--tracking-uri")
    parser.add_argument("--experiment-name", default=defaults.experiment_name)
    parser.add_argument("--judge-model", default=defaults.judge_model)
    parser.add_argument("--judge-questions", type=int, default=defaults.judge_questions,
                        help="Perguntas julgadas por trial (as últimas da validação).")
    parser.add_argument("--tune-logging-steps", action="store_true")
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--finish-pending", action="store_true", help="Só julga/fecha trials interrompidos.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--generate", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.n_trials < 1 or args.judge_questions < 1 or not 0 <= args.seed < 2**32:
        parser.error("n-trials e judge-questions devem ser positivos; seed entre 0 e 2**32 - 1.")
    if not args.study_name or any(not (c.isascii() and (c.isalnum() or c in "-_")) for c in args.study_name):
        parser.error("study-name deve conter apenas letras, números, hífen e sublinhado.")
    return args


def check_signature(settings: JudgeStudySettings) -> dict:
    spec = settings.signature()
    path = settings.study_dir / "study_config.json"
    if path.exists() and json.loads(path.read_text()) != spec:
        raise ValueError("Dados, código, juiz, seed ou espaço de busca mudaram. Use outro --study-name.")
    base.write_json(path, spec)
    return spec


def main(argv=None):
    args = parse_args(argv)
    if args.generate:
        GenerationStep.run_in_worker(args.generate)
        return
    settings = JudgeStudySettings(
        study_name=args.study_name, output_dir=args.output_dir, experiment_name=args.experiment_name,
        tracking_uri=args.tracking_uri, seed=args.seed, n_trials=args.n_trials, judge_model=args.judge_model,
        judge_questions=args.judge_questions, tune_logging_steps=args.tune_logging_steps, extended=args.extended,
    )
    if args.dry_run:
        print(json.dumps(dict(study=settings.signature(), output_dir=str(settings.study_dir),
                              new_trials=settings.n_trials, direction="maximize"), ensure_ascii=False, indent=2))
        return

    optuna = base.import_optuna()
    import mlflow
    settings.study_dir.mkdir(parents=True, exist_ok=True)
    spec = check_signature(settings)
    tracking_uri, experiment = configure_tracking(settings.output_dir.resolve(), settings.experiment_name,
                                                  settings.tracking_uri)
    objective = JudgeObjective(
        settings, tracking_uri, mlflow,
        trainer=TrainingStep(), generator=GenerationStep(),
        scorer=JudgeScorer(LLMJudge(settings.judge_model, options=OPCOES_DETERMINISTICAS)),
    )
    study = JudgeStudy(settings, optuna, objective)
    with mlflow.start_run(run_name=settings.study_name):
        mlflow.log_dict(spec, "study_config.json")
        study.finish_pending()
        if not args.finish_pending:
            study.run(settings.n_trials)
        study.export(mlflow)
    print(f"Resultados: {settings.study_dir}")
    print(f"MLflow: {tracking_uri}; experimento: {experiment.name}")


if __name__ == "__main__":
    main()
