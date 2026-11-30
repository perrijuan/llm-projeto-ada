"""Generate clearly synthetic test data; no training, judge calls, or real questions."""

import argparse
from contextlib import closing
import csv
from pathlib import Path
import sqlite3

import optuna
from optuna.distributions import CategoricalDistribution, FloatDistribution
from optuna.trial import TrialState, create_trial


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_studies(path):
    uri = f"sqlite:///{path.as_posix()}"
    judge = optuna.create_study(storage=uri, study_name="SYNTHETIC-judge", direction="maximize")
    loss = optuna.create_study(storage=uri, study_name="SYNTHETIC-loss", direction="minimize")
    distributions = {
        "num_train_epochs": CategoricalDistribution([1, 2, 3, 4, 5]),
        "learning_rate": FloatDistribution(5e-5, 3e-4, log=True),
        "warmup_ratio": CategoricalDistribution([0., .03, .05, .1]),
    }
    rows = []
    for i in range(12):
        params = {"num_train_epochs": 1 + i % 5, "learning_rate": 5.2e-5 + i * 2e-5,
                  "warmup_ratio": [0., .03, .05, .1][i % 4]}
        value = 5.2 + 0.15 * i + 0.04 * (i % 5)
        eval_loss = 1.5 - 0.035 * i + 0.025 * (i % 4)
        row = dict(trial=i, state="COMPLETE", llm_judge_mean=value,
                   final_eval_loss=eval_loss, llm_judge_std=1.2 + .03 * i,
                   mlflow_run_id=f"synthetic-run-{i:02d}", **params)
        rows.append(row)
        judge.add_trial(create_trial(value=value, params=params, distributions=distributions,
                                     user_attrs={key: row[key] for key in
                                                 ("final_eval_loss", "llm_judge_std", "mlflow_run_id")}))
        if i < 3:
            loss.add_trial(create_trial(value=eval_loss, params=params, distributions=distributions))
    for state in (TrialState.FAIL, TrialState.PRUNED, TrialState.RUNNING, TrialState.WAITING):
        number = len(judge.trials)
        judge.add_trial(create_trial(state=state))
        rows.append(dict(trial=number, state=state.name))
    optuna.create_study(storage=uri, study_name="SYNTHETIC-empty", direction="minimize")
    return rows


def make_mlflow(path, rows):
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE runs (run_uuid TEXT PRIMARY KEY, experiment_id INTEGER,
                               status TEXT, lifecycle_stage TEXT);
            CREATE TABLE tags (run_uuid TEXT, key TEXT, value TEXT);
            CREATE TABLE params (run_uuid TEXT, key TEXT, value TEXT);
            CREATE TABLE latest_metrics (run_uuid TEXT, key TEXT, value REAL, is_nan INTEGER);
        """)
        db.execute("INSERT INTO runs VALUES ('synthetic-parent', 1, 'FINISHED', 'active')")
        for row in rows[:12]:
            run_id = row["mlflow_run_id"]
            db.execute("INSERT INTO runs VALUES (?, 1, 'FINISHED', 'active')", (run_id,))
            db.executemany("INSERT INTO tags VALUES (?, ?, ?)", [
                (run_id, "optuna_study", "SYNTHETIC-judge"),
                (run_id, "optuna_trial", str(row["trial"])),
                (run_id, "objective", "llm_judge_mean"),
            ])
            params = dict(train_examples=360, validation_examples=40, seed=42,
                          num_train_epochs=row["num_train_epochs"],
                          learning_rate=row["learning_rate"], warmup_ratio=row["warmup_ratio"])
            db.executemany("INSERT INTO params VALUES (?, ?, ?)",
                           [(run_id, key, val) for key, val in params.items()])
            metrics = dict(llm_judge_minimum=0, llm_judge_n=40, llm_judge_zeros=2,
                           training_wall_seconds=180 + row["trial"] * 20, peak_vram_gib=11.2,
                           **{key: row[key] for key in ("final_eval_loss", "llm_judge_mean", "llm_judge_std")})
            db.executemany("INSERT INTO latest_metrics VALUES (?, ?, ?, 0)",
                           [(run_id, key, val) for key, val in metrics.items()])


def make_eval(path):
    rows = []
    for i in range(36):
        base = (3 * i + i // 3) % 11
        qlora = max(0, min(10, base + [2, 1, -1, 0, 3][i % 5]))
        rows.append(dict(
            indice_avaliacao=i + 4, pergunta=f"SYNTHETIC question {i}", resposta_dataset="Placeholder reference",
            resposta_base="B" * (5 + 2 * i), resposta_qlora="Q" * (5 + 2 * i + i % 3),
            seed=42, modelo_base="SYNTHETIC/Qwen3.5-4B", quantizacao_bits=4, max_new_tokens=160,
            bert_p_base=.8, bert_r_base=.75, bert_f1_base=.73 + base * .02,
            llm_score_base=base, llm_justificativa_base="SYNTHETIC scoring",
            bert_p_qlora=.82, bert_r_qlora=.76, bert_f1_qlora=.72 + qlora * .02,
            llm_score_qlora=qlora, llm_justificativa_qlora="SYNTHETIC scoring",
        ))
    rows[0].update(llm_score_base=0, llm_justificativa_base="Erro na chamada do Ollama: synthetic fixture")
    rows[1].update(llm_score_qlora=0, llm_justificativa_qlora="Resposta ou referência vazia.")
    rows[2].update(llm_score_qlora=None)
    write_csv(path, list(rows[0]), rows)
    write_csv(path.with_name("eval_empty.csv"), list(rows[0]), [])
    write_csv(path.with_name("eval_invalid.csv"), ["not_a_score"], [{"not_a_score": "SYNTHETIC"}])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New, non-existing directory")
    args = parser.parse_args()
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    rows = make_studies(dest / "optuna.db")
    write_csv(dest / "trials.csv", list(rows[0]), rows)
    make_mlflow(dest / "mlflow.db", rows)
    make_eval(dest / "eval_comparisons.csv")
    print(f"SYNTHETIC fixtures written to {dest}")


if __name__ == "__main__":
    main()
