"""Local, read-only baseline analysis for LLM-ADA experiment exports."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


LOSS = "final_eval_loss"
JUDGE = "llm_judge_mean"
JUDGE_METRICS = ("llm_judge_std", "llm_judge_minimum", "llm_judge_n", "llm_judge_zeros")
PARAMS = ("num_train_epochs", "learning_rate", "warmup_ratio", "logging_steps",
          "weight_decay", "lr_scheduler_type")
OTHER_METRICS = ("training_wall_seconds", "peak_vram_gib")
STATES = ("COMPLETE", "FAIL", "PRUNED", "RUNNING", "WAITING")
CONFIG = ("modelo_base", "seed", "quantizacao_bits", "max_new_tokens")
KINDS = ("base", "qlora")
BOOT_SEED = 42
BOOT_RESAMPLES = 10_000


def cell(value):
    if isinstance(value, (float, np.floating)):
        return f"{value:.6g}" if np.isfinite(value) else "—"
    return str(value).replace("|", r"\|").replace("\n", " ") if value is not None else "—"


def table(headers, rows):
    return ["| " + " | ".join(map(cell, row)) + " |" for row in
            [headers, ["---"] * len(headers), *rows]]


def number(value):
    try:
        x = float(value)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def spearman(x, y):
    xy = pd.DataFrame({"x": x, "y": y}).dropna()
    n = len(xy)
    if n < 3 or min(xy.nunique()) < 2:
        return f"not estimable (n={n}; needs ≥3 pairs and variation)"
    rho = xy.rank().corr().iloc[0, 1]
    return f"ρ={rho:+.3f} (n={n})"


def read_sqlite(path):
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


def load_mlflow(path):
    """Read only trial-tagged runs, not parent/summary runs or training curves."""
    runs = {}
    with closing(read_sqlite(path)) as db:
        for run_id, experiment, status, study, trial, objective in db.execute("""
            SELECT r.run_uuid, r.experiment_id, r.status, s.value, t.value, o.value
            FROM runs r
            JOIN tags s ON s.run_uuid = r.run_uuid AND s.key = 'optuna_study'
            JOIN tags t ON t.run_uuid = r.run_uuid AND t.key = 'optuna_trial'
            LEFT JOIN tags o ON o.run_uuid = r.run_uuid AND o.key = 'objective'
            WHERE r.lifecycle_stage = 'active'
        """):
            runs[run_id] = dict(trial=int(trial), experiment=experiment, study=study,
                                status=status, objective=objective, mlflow_run_id=run_id)
        for run_id, key, value in db.execute("SELECT run_uuid, key, value FROM params"):
            if run_id in runs and key in (*PARAMS, "model_id", "seed",
                                          "train_examples", "validation_examples"):
                runs[run_id][key] = value
        for run_id, key, value, is_nan in db.execute(
                "SELECT run_uuid, key, value, is_nan FROM latest_metrics"):
            if run_id in runs and not is_nan and key in (LOSS, JUDGE, *JUDGE_METRICS, *OTHER_METRICS):
                runs[run_id][key] = number(value)
    return runs


def enrich(row, runs):
    match = runs.get(row.get("mlflow_run_id"))
    if match is not None and match["trial"] == row["trial"]:
        for key, value in match.items():
            if key not in {"trial", "experiment", "study", "status", "objective"}:
                if key not in row or pd.isna(row[key]):
                    row[key] = value
    return row


def optuna_studies(path, runs):
    import optuna

    # Optuna's loader can initialize/check schema; never give it the original.
    with TemporaryDirectory() as tmp:
        copy = Path(tmp) / "optuna.db"
        with closing(read_sqlite(path)) as source, closing(sqlite3.connect(copy)) as target:
            schema = {r[0] for r in source.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {"studies", "trials", "trial_values"} <= schema:
                raise ValueError("not an Optuna SQLite database")
            source.backup(target)
        uri = f"sqlite:///{copy.as_posix()}"
        for name in optuna.study.get_all_study_names(storage=uri):
            study = optuna.load_study(study_name=name, storage=uri)
            if len(study.directions) != 1:
                yield name, None, [], None
                continue
            maximize = study.direction.name == "MAXIMIZE"
            # The project has one maximize and one minimize objective.
            objective = JUDGE if maximize else LOSS
            if study.metric_names and study.metric_names[0] in (JUDGE, LOSS):
                objective = study.metric_names[0]
            rows = [enrich({**t.user_attrs, **t.params, "trial": t.number,
                            "state": t.state.name, objective: t.value}, runs)
                    for t in study.get_trials(deepcopy=False)]
            yield name, objective, rows, study


def csv_studies(path, runs):
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype={"mlflow_run_id": str})
    if not {"trial", "state"} <= set(frame.columns):
        raise ValueError("trials.csv must contain trial and state")
    objective = JUDGE if JUDGE in frame else LOSS if LOSS in frame else None
    if objective is None:
        raise ValueError(f"trials.csv must contain {JUDGE} or {LOSS}")
    trial = pd.to_numeric(frame["trial"], errors="coerce")
    if not (trial.ge(0) & trial.mod(1).eq(0)).all() or trial.duplicated().any():
        raise ValueError("trial identifiers must be unique nonnegative integers")
    frame["trial"] = trial.astype(int)
    yield path.parent.name, objective, [enrich(row, runs) for row in frame.to_dict("records")], None


def mlflow_studies(runs):
    groups = defaultdict(list)
    for row in runs.values():
        groups[row["experiment"], row["study"]].append(row)
    for (experiment, study), rows in sorted(groups.items()):
        objective = JUDGE if any(r.get("objective") == JUDGE or JUDGE in r for r in rows) else LOSS
        for row in rows:
            status = row["status"]
            if status == "FINISHED":
                row["state"] = "COMPLETE" if np.isfinite(number(row.get(objective))) else "NO_OBJECTIVE"
            else:
                row["state"] = {"FAILED": "FAIL", "KILLED": "KILLED",
                                "SCHEDULED": "WAITING"}.get(status, status)
        yield f"{study} (MLflow experiment {experiment})", objective, rows, None


def save(fig, path):
    from matplotlib import pyplot as plt

    fig.tight_layout()
    fig.savefig(path, dpi=145)
    plt.close(fig)


def plot_study(frame, name, objective, maximize, prefix):
    from matplotlib import pyplot as plt

    frame = frame.sort_values("trial")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(frame["trial"], frame[objective], label="Completed trial")
    incumbent = frame[objective].cummax() if maximize else frame[objective].cummin()
    ax.step(frame["trial"], incumbent, where="post", color="#de7025", label="Best so far")
    ax.set(title=name, xlabel="Trial", ylabel=objective)
    ax.legend()
    save(fig, prefix.with_name(prefix.name + "-history.png"))

    params = [p for p in PARAMS if p in frame and frame[p].notna().any()]
    if not params:
        return
    fig, axes = plt.subplots((len(params) + 1) // 2, 2, squeeze=False,
                             figsize=(10, 3.1 * ((len(params) + 1) // 2)))
    for ax, param in zip(axes.flat, params):
        part = frame.loc[frame[param].notna(), [param, objective]]
        numeric = pd.to_numeric(part[param], errors="coerce")
        x = numeric if numeric.notna().all() else part[param].astype(str)
        ax.scatter(x, part[objective], alpha=0.7)
        if param == "learning_rate" and numeric.gt(0).all():
            ax.set_xscale("log")
        ax.set(xlabel=param, ylabel=objective)
    for ax in list(axes.flat)[len(params):]:
        ax.set_visible(False)
    fig.suptitle(name)
    save(fig, prefix.with_name(prefix.name + "-parameters.png"))


def analyze_study(name, objective, rows, study, prefix):
    lines = [f"### {name}"]
    if objective is None:
        return lines + ["Skipped: multi-objective Optuna study; no scalar best value."]
    counts = Counter(str(r["state"]).upper() for r in rows)
    states = [*STATES, *sorted(counts.keys() - set(STATES))]
    lines += ["Trials: " + ", ".join(f"{s}={counts[s]}" for s in states) + "."]
    maximize = study.direction.name == "MAXIMIZE" if study is not None else objective == JUDGE
    records = [{**r, objective: number(r.get(objective))} for r in rows
               if str(r["state"]).upper() == "COMPLETE"]
    frame = pd.DataFrame(records).dropna(subset=[objective]) if records else pd.DataFrame()
    if counts["COMPLETE"] > len(frame):
        lines += [f"Excluded {counts['COMPLETE'] - len(frame)} COMPLETE trial(s) with invalid/missing objective."]
    if frame.empty:
        return lines + [f"No completed trial with a finite {objective}; no plots or fANOVA."]
    frame = frame.sort_values([objective, "trial"], ascending=[not maximize, True])
    best = frame.iloc[0]
    lines += [f"Best {objective} ({'maximize' if maximize else 'minimize'}): "
              f"**{cell(best[objective])}** (trial {best['trial']}).", ""]
    columns = list(dict.fromkeys(["trial", objective, LOSS, JUDGE, *JUDGE_METRICS,
                                  *OTHER_METRICS, "model_id", "seed", *PARAMS]))
    columns = [c for c in columns if c in frame and frame[c].notna().any()]
    lines += table(columns, frame[columns].head(5).itertuples(index=False, name=None))
    if LOSS in frame and JUDGE in frame:
        lines += ["", "Same-trial loss vs judge: " + spearman(
            frame[LOSS].map(number), frame[JUDGE].map(number)) + "."]
    plot_study(frame, name, objective, maximize, prefix)
    if len(frame) < 10:
        importance = f"not run ({len(frame)} finite completed trials; requires ≥10)"
    elif study is None:
        importance = "not run (original Optuna SQLite study/distributions required)"
    else:
        from optuna.importance import FanovaImportanceEvaluator, get_param_importances
        try:
            weights = get_param_importances(study, evaluator=FanovaImportanceEvaluator(seed=BOOT_SEED))
            importance = ", ".join(f"{key}={weight:.3f}" for key, weight in weights.items())
            importance = importance + " (exploratory, not causal)" if importance else "no shared varying parameters"
        except (ImportError, ValueError, RuntimeError, ZeroDivisionError) as error:
            importance = f"not estimable ({error})"
    return lines + ["", f"fANOVA: {importance}."]


def bootstrap_mean(delta):
    rng = np.random.default_rng(BOOT_SEED)
    samples = np.concatenate([
        rng.choice(delta, size=(min(500, BOOT_RESAMPLES - start), len(delta))).mean(axis=1)
        for start in range(0, BOOT_RESAMPLES, 500)
    ])
    return np.quantile(samples, [0.025, 0.975])


def eval_groups(path):
    frame = pd.read_csv(path, encoding="utf-8-sig")
    required = {f"llm_score_{kind}" for kind in KINDS}
    if not required <= set(frame):
        raise ValueError(f"missing columns: {', '.join(sorted(required - set(frame)))}")
    if frame.empty:
        return
    config = [c for c in CONFIG if c in frame]
    groups = frame.groupby(config, dropna=False, sort=False) if config else [((), frame)]
    for keys, part in groups:
        cfg = ", ".join(f"{k}={cell(v)}" for k, v in zip(config, keys))
        yield cfg or "unlabelled config", part


def analyze_eval(frame, label, prefix):
    lines = [f"### {label}"]
    raw_n = len(frame)
    duplicated = frame["indice_avaliacao"].notna() & frame["indice_avaliacao"].duplicated(keep=False) \
        if "indice_avaliacao" in frame else pd.Series(False, index=frame.index)
    if duplicated.any():
        lines += [f"Excluded {duplicated.sum()} rows with ambiguous duplicate evaluation indices."]
    frame = frame.loc[~duplicated]
    scores = {}
    rows = []
    for kind in KINDS:
        raw = pd.to_numeric(frame[f"llm_score_{kind}"], errors="coerce")
        valid = raw.between(0, 10) & raw.mod(1).eq(0)
        score = scores[kind] = raw.where(valid)
        zero = score.eq(0)
        reason = frame.get(f"llm_justificativa_{kind}")
        if reason is not None:
            reason = reason.astype("string")
            exception = reason.str.startswith("Erro na chamada do Ollama:", na=False) & zero
            empty = reason.str.startswith("Resposta ou referência vazia.", na=False) & zero
            fallback = int((exception | empty).sum())
            exception_n, empty_n = int(exception.sum()), int(empty.sum())
        else:
            fallback = exception_n = empty_n = None
        bert = [frame[f"bert_{metric}_{kind}"].map(number).mean()
                if f"bert_{metric}_{kind}" in frame else None for metric in ("p", "r", "f1")]
        rows.append((kind, int(valid.sum()), int((~valid).sum()), score.mean(), int(zero.sum()),
                     fallback, exception_n, empty_n, *bert))
    lines += ["", *table(("Variant", "Valid", "Missing/invalid", "Mean (all valid)", "Zeros",
                          "Known fallbacks", "Exceptions", "Empty answer/reference",
                          "Mean BERT-P", "Mean BERT-R", "Mean BERT-F1"), rows)]
    lines += ["Known fallback zeros are included per the exported metric. Other zeros may be genuine "
              "or silent fallbacks (e.g. missing nota); they cannot always be distinguished."]
    for kind, score in scores.items():
        f1 = frame.get(f"bert_f1_{kind}")
        answer = frame.get(f"resposta_{kind}")
        lines += [f"- {kind} judge vs BERTScore F1: " +
                  (spearman(score, f1.map(number)) if f1 is not None else "no column") + "."]
        lines += [f"- {kind} judge vs answer length (characters): " +
                  (spearman(score, answer.fillna("").astype(str).str.len())
                   if answer is not None else "no column") + " (association, not causal)."]
    paired = pd.DataFrame(scores).dropna()
    n = len(paired)
    lines += ["", f"Rows: {raw_n}; paired valid scores: {n}; excluded from pairing: {raw_n - n}."]
    if not n:
        return lines + ["No valid pairs; no paired statistics or histogram."]
    delta = (paired["qlora"] - paired["base"]).to_numpy(dtype=float)
    lo, hi = bootstrap_mean(delta)
    lines += [f"Paired means: base **{paired['base'].mean():.3f}**, QLoRA **{paired['qlora'].mean():.3f}**; "
              f"QLoRA − base **{delta.mean():+.3f}** (paired percentile bootstrap 95% CI "
              f"[{lo:+.3f}, {hi:+.3f}]; {BOOT_RESAMPLES:,} resamples, seed {BOOT_SEED}).",
              f"QLoRA wins/ties/losses: {sum(delta > 0)}/{sum(delta == 0)}/{sum(delta < 0)}."]
    sd = delta.std(ddof=1) if n >= 2 else np.nan
    if sd > 0:
        mde = (1.959964 + 0.841621) * sd / np.sqrt(n)
        lines += [f"Paired SD={sd:.3f}; approximate minimum detectable difference **{mde:.3f}** points "
                  "(two-sided α=0.05, 80% power, normal approximation; independent questions)."]
    else:
        lines += ["MDE not estimable (<2 pairs or no observed variation); a degenerate CI is not evidence of precision."]
    if n >= 2 and np.any(delta):
        try:
            from scipy.stats import wilcoxon
        except ImportError:
            lines += ["Wilcoxon not run (optional scipy unavailable)."]
        else:
            test = wilcoxon(delta, alternative="two-sided")
            lines += [f"Wilcoxon signed-rank (two-sided): W={test.statistic:g}, p={test.pvalue:.4g}."]
    else:
        lines += ["Wilcoxon not run (<2 pairs or all deltas zero)."]

    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist([paired["base"], paired["qlora"]], bins=np.arange(-0.5, 11.5),
            label=["Base", "QLoRA"], color=["#3767ac", "#de7025"])
    ax.set(title=f"Judge score distribution (paired N={n})", xlabel="Judge score",
           ylabel="Questions", xticks=range(11))
    ax.legend()
    save(fig, prefix.with_name(prefix.name + "-histogram.png"))
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optuna-db", type=Path)
    parser.add_argument("--trials-csv", type=Path, nargs="+", action="extend", default=[])
    parser.add_argument("--mlflow-db", type=Path)
    parser.add_argument("--eval-csv", type=Path, nargs="+", action="extend", default=[])
    parser.add_argument("--out", type=Path, help="Directory for summary.md and PNGs")
    parser.add_argument("--synthetic", action="store_true", help="Label fixture output as not real results")
    args = parser.parse_args(argv)
    paths = [p for p in (args.optuna_db, args.mlflow_db, *args.trials_csv, *args.eval_csv) if p]
    if not paths:
        print("No result files supplied. Pass --optuna-db, --trials-csv, --mlflow-db, or --eval-csv with --out.")
        return 0
    if not args.out:
        parser.error("--out is required when supplying input files")
    for path in paths:
        if not path.is_file():
            parser.error(f"input file not found: {path}")

    import matplotlib

    matplotlib.use("Agg")
    args.out.mkdir(parents=True, exist_ok=True)
    lines = ["# LLM-ADA baseline analysis", ""]
    if args.synthetic:
        lines += ["**SYNTHETIC CHECK — not experiment results.**", ""]
    lines += ["Sources are reported separately; overlapping exports are not independent runs. "
              "MLflow enriches trials only by matching run ID and trial number.", ""]
    runs = {}
    errors = []
    if args.mlflow_db:
        try:
            runs = load_mlflow(args.mlflow_db)
        except (sqlite3.Error, ValueError) as error:
            errors.append(f"{args.mlflow_db}: {error}")
    sources = []
    if args.optuna_db:
        sources.append((f"Optuna SQLite: {args.optuna_db}", optuna_studies(args.optuna_db, runs)))
    sources.extend((f"Trial CSV: {path}", csv_studies(path, runs)) for path in args.trials_csv)
    if args.mlflow_db:
        sources.append((f"MLflow SQLite: {args.mlflow_db}", mlflow_studies(runs)))
    for source_id, (title, studies) in enumerate(sources, 1):
        lines += [f"## {title}", ""]
        try:
            study_id = 0
            for study_id, (name, objective, rows, study) in enumerate(studies, 1):
                lines += analyze_study(name, objective, rows, study,
                                       args.out / f"study-{source_id}-{study_id}") + [""]
            if not study_id:
                lines += ["No studies or tagged trials found.", ""]
        except (sqlite3.Error, ValueError, RuntimeError, ImportError) as error:
            errors.append(f"{title}: {error}")
    for csv_id, path in enumerate(args.eval_csv, 1):
        lines += [f"## Evaluation CSV: {path}", ""]
        try:
            group_id = 0
            for group_id, (label, frame) in enumerate(eval_groups(path), 1):
                lines += analyze_eval(frame, label, args.out / f"eval-{csv_id}-{group_id}") + [""]
            if not group_id:
                lines += ["No rows in evaluation CSV.", ""]
        except ValueError as error:
            errors.append(f"{path}: {error}")
    lines += ["## Interpretation", "",
              "- Optimize mean judge score on a fixed tuning split; report paired delta over the same "
              "base questions on a separate untouched test split. Validation loss is a proxy, not the target.",
              "- Repeat top configurations across training seeds and repeat judging on a subset to "
              "measure judge noise; between-question SD is not repeat-judge variance.",
              "- Audit clinical errors, fallback rates, low scores, verbosity, runtime and VRAM; "
              "don't select a costly or unsafe configuration on a tiny score difference alone."]
    if errors:
        lines += ["", "## Input errors", "", *[f"- {error}" for error in errors]]
    summary = "\n".join(lines) + "\n"
    (args.out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary, end="")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
