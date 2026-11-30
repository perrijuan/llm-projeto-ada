# LLM-ADA baseline analysis

Run the scripts from the repository root, with private inputs and outputs
outside the checkout. No model, GPU, MLflow server, or network is used by
the analysis. All inputs are read-only; provide a fresh output directory
for each report. Install `numpy pandas matplotlib optuna
scikit-learn` in an analysis environment. `sqlite3` is built into Python;
`scipy` also enables the Wilcoxon test.

```sh
python analise/analyze.py --optuna-db /export/optuna.db --mlflow-db /export/mlflow.db \
  --trials-csv /export/study/trials.csv --eval-csv /export/4b/eval_comparisons.csv \
  /export/9b/eval_comparisons.csv --out /export/baseline-report
```

Supply any subset. To analyze multiple Optuna or MLflow database files, run
once per database or database pair. Sources are shown separately; don't sum
counts from overlapping exports. SQLite inputs must be consistent backups
(not a copy of just the main file while its live WAL contains writes).
Use the same Optuna version as the export if its schema differs.

The analysis uses the exact field names from the project:

- Main `eval.py:95–104`: `llm_score_base/qlora`, `llm_justificativa_base/qlora`,
  `bert_p_base/qlora`, `bert_r_base/qlora`, `bert_f1_base/qlora`,
  `resposta_base/qlora`, `indice_avaliacao`, `modelo_base`, `seed`,
  `quantizacao_bits`, `max_new_tokens`. A slash denotes two columns.
- Main `optuna.py:53–61,117–119,130–138,213–216,234–236`: `trial`, `state`,
  `final_eval_loss`, `mlflow_run_id`, `num_train_epochs`, `learning_rate`,
  `warmup_ratio`, optional `logging_steps`, `weight_decay` and
  `lr_scheduler_type`, metrics `training_wall_seconds` and `peak_vram_gib`,
  and MLflow tags `optuna_trial` and `optuna_study`.
  Main `mlflow_tracking.py:34–36,54–57` logs `train_examples`,
  `validation_examples`, and the passed final metrics.
- `optuna-judge:llm_ada/hpo/optuna_judge.py:36,149–166,192–195,215–236,258–275,298–300`:
  Optuna maximizes the value `llm_judge_mean`; the normal path stores
  `final_eval_loss` and `llm_judge_std` as user attrs and CSV extras.
  `llm_judge_minimum`, `llm_judge_n`, and `llm_judge_zeros` are only
  written as MLflow metrics / `judge_result.json`; they're available here
  through `--mlflow-db`. Resumed trials may also lack `llm_judge_std`
  in Optuna/CSV. The MLflow judge runs have `objective=llm_judge_mean`.

The paired analysis uses Base and QLoRA scores from the same row, never pairs
by row position across files, and reports each model/seed/config separately.
If an adapter isn't identified in the CSV, name the source directory for the
adapter/config. Bootstrap and MDE are conditional on the available questions,
not uncertainty across training seeds or repeated judge calls. The analysis
counts but does not reinterpret explicit fallback zeros; it rejects invalid
or missing scores from pairing. MLflow run status cannot recover all true
Optuna states; prefer the Optuna DB for trial counts and fANOVA.

See the [statistical plan](plano-estatistico.md) for the separate 9B vs 4B
comparison protocol and judge reliability checks.

Synthetic check:

```sh
workdir="$(mktemp -d)"
python analise/make_fixture.py --out "$workdir/fixture"
python analise/analyze.py --synthetic --optuna-db "$workdir/fixture/optuna.db" \
  --mlflow-db "$workdir/fixture/mlflow.db" --trials-csv "$workdir/fixture/trials.csv" \
  --eval-csv "$workdir/fixture/eval_comparisons.csv" "$workdir/fixture/eval_empty.csv" \
  --out "$workdir/report"
python analise/analyze.py
```
