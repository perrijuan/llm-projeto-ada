# HPO

Contribuidores ativos: perii

## Propósito

Procura os hiperparâmetros de treino que dão a menor `eval_loss` final, treinando vários modelos em sequência com Optuna e registrando cada um no MLflow. Não usa as métricas do `eval.py`: o objetivo é só a perda de validação.

## Estrutura

```
llm_ada/hpo/
├── optuna.py            estudo Optuna, worker de cada trial, exportação
├── run_experiments.py   orçamento total de trials e escolha do melhor
└── mlflow_tracking.py   ajudantes do MLflow
```

## Principais partes

| Nome | Arquivo | O que faz |
|---|---|---|
| `SEARCH_SPACE` / `BASELINE` | `llm_ada/hpo/optuna.py` | Épocas 1 a 5, learning rate de 5e-5 a 3e-4 (log), warmup 0/0.03/0.05/0.1. O primeiro trial é o baseline |
| `suggest_params` | `llm_ada/hpo/optuna.py` | Sorteia os parâmetros; `--extended` também varia `weight_decay` e `lr_scheduler_type` |
| `experiment_spec` | `llm_ada/hpo/optuna.py` | A assinatura do estudo: hashes do dataset e dos arquivos de código |
| `run_worker` | `llm_ada/hpo/optuna.py` | O treino de um trial, rodado em subprocesso com `--worker` |
| `export_study` | `llm_ada/hpo/optuna.py` | `trials.csv`, `best_params.json`, gráficos HTML e importância dos parâmetros |
| `import_optuna` | `llm_ada/hpo/optuna.py` | Importa o pacote `optuna` instalado sem cair no próprio `optuna.py` |
| `main` | `llm_ada/hpo/run_experiments.py` | Desconta tentativas já feitas de `--experiments` e roda só o que falta |
| `save_best_trial` | `llm_ada/hpo/run_experiments.py` | Grava `best_trial.json` com o caminho do adaptador vencedor |
| `configure_tracking`, `trial_run`, `log_trial_setup`, `log_trial_results` | `llm_ada/hpo/mlflow_tracking.py` | SQLite local, run filho por trial, snapshots de config e versões, métricas e adaptador |

## Como funciona

```mermaid
graph TD
    A[run_experiments --experiments N] -->|faltam M| B[optuna.main --n-trials M]
    B --> C{study_config.json bate?}
    C -->|não| X[erro: use outro --study-name]
    C -->|sim| D[create_study TPE, sqlite optuna.db]
    D --> E[objective: trial_000N]
    E -->|subprocess -m llm_ada.hpo.optuna --worker| F[run_worker]
    F -->|load_data, load_model, SFTTrainer| G[result.json: final_eval_loss]
    G --> E
    E --> H[export_study]
    H --> I[save_best_trial: best_trial.json]
```

- Cada trial roda num processo separado, um por vez (`n_jobs=1`), para começar do base limpo e não disputar a GPU.
- O sampler é TPE com 5 trials aleatórios iniciais e sem pruning.
- Um trial que falha vira `TrialExecutionError`; o estudo continua e o log fica em `worker.log`.
- O seed é fixo (42 em `optuna.py`, 8565324 em `run_experiments.py`), ao contrário do treino normal.
- O adaptador de cada trial fica em `saida/hpo/<estudo>/trial_NNNN/adapter`, com `seed.txt`, mas **sem** `comparisons.json`. Por isso o `eval.py --modelo` não aceita essa pasta diretamente. Veja [Avaliar outro modelo](../features/avaliar-outro-modelo.md).

## Integração

Usa [Dados](dados.md), [Modelo](modelo.md) e as constantes de [Treino](treino.md). O guia completo está em `docs/HPO.md`, `docs/MLFLOW_GUIDE.md` e `docs/RUN_EXPERIMENTS.md`.

## Onde mexer

O espaço de busca está em `SEARCH_SPACE` e em `suggest_params`. Lembre que qualquer mudança em `optuna.py`, `train.py`, `data_clean.py`, `qwen_core.py`, `mlflow_tracking.py` ou no dataset muda a assinatura; um estudo existente não será retomado e será preciso usar outro `--study-name`.

## Arquivos principais

| Arquivo | Função |
|---|---|
| `llm_ada/hpo/optuna.py` | Estudo e worker |
| `llm_ada/hpo/run_experiments.py` | Orçamento e melhor trial |
| `llm_ada/hpo/mlflow_tracking.py` | MLflow |
| `requirements-hpo.txt` | optuna, mlflow, plotly, scikit-learn |
| `tests/test_optuna_training.py`, `tests/test_experiments.py`, `tests/test_mlflow_tracking.py` | 11 testes; 9 são pulados sem optuna e mlflow |
