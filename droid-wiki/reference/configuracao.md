# Configuração

Não há arquivo de config: tudo fica em constantes no topo dos módulos ou em argumentos de linha de comando.

## Constantes

| Constante | Valor | Arquivo |
|---|---|---|
| `MODEL_ID` | `"unsloth/Qwen3.5-4B"` | `llm_ada/treino/train.py` |
| `DATASET_PATH` | `<raiz>/dataset/dataset.xlsx` | `llm_ada/treino/train.py` |
| `OUTPUT_DIR` | `<raiz>/saida/qwen35-4b-medpt` | `llm_ada/treino/train.py` |
| `EVAL_RATIO` | `0.10` | `llm_ada/treino/train.py` |
| `PREVIEW_COUNT` | `3` | `llm_ada/treino/train.py` |
| `MAX_LENGTH` | `768` | `llm_ada/treino/train.py` |
| `SEED` | `None` (sorteia) | `llm_ada/treino/train.py` |
| `EVAL_QUESTION_LIMIT` | `300` | `llm_ada/avaliacao/eval.py` |
| `MAX_NEW_TOKENS` | `160` | `llm_ada/avaliacao/eval.py` |
| `MODELO_JUIZ` | `"atla/selene-mini"` | `llm_ada/avaliacao/eval.py` |
| `SEARCH_SPACE`, `BASELINE` | ver [HPO](../systems/hpo.md) | `llm_ada/hpo/optuna.py` |
| `DEFAULT_EXPERIMENTS` | `2` | `llm_ada/hpo/run_experiments.py` |

## Linha de comando

| Comando | Opções |
|---|---|
| `python -m llm_ada.treino.train` | nenhuma |
| `python -m llm_ada.avaliacao.eval` | `--dry-run`, `--modelo PASTA` |
| `python -m llm_ada.benchmark.benchmark` | `BENCH_DIR [OUT.txt] [--plots]` |
| `python -m llm_ada.benchmark.benchmark_plots` | `BENCH_DIR [--output PASTA]` |
| `python -m llm_ada.hpo.optuna` | `--n-trials` (12), `--seed` (42), `--study-name`, `--output-dir`, `--tracking-uri`, `--experiment-name`, `--tune-logging-steps`, `--extended`, `--log-transformers-model`, `--dry-run` |
| `python -m llm_ada.hpo.run_experiments` | `--experiments` (2), `--study-name`, `--output-dir`, `--seed` (8565324), `--extended`, `--dry-run` |

## Variáveis de ambiente

| Variável | Uso |
|---|---|
| `HF_TOKEN` | Download do modelo, se o Hugging Face exigir |
| `TOKENIZERS_PARALLELISM` | `false` no `.env.example` |
| `HF_MLFLOW_LOG_ARTIFACTS` | Forçada para `FALSE` pelo worker do HPO |

O `.env.example` não é carregado pelos scripts.
