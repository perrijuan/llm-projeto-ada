# Em números

Dados coletados em 14/11/2026, sobre a árvore de trabalho local (branch `eval-duas-etapas`, base `a06c78e`).

## Tamanho

| Tipo | Arquivos | Linhas |
|---|---|---|
| Python em `llm_ada/` | 10 módulos (+ 7 `__init__.py`) | 1.640 |
| Testes em `tests/` | 6 | 704 |
| Markdown (README, `docs/`, `dataset/`) | 7 | 753 |
| Config (`requirements*.txt`, `.gitignore`, `.env.example`) | 4 | 77 |

Proporção teste/código: cerca de 0,43 linha de teste por linha de código.

```mermaid
xychart-beta horizontal
    title "Linhas por arquivo Python (maiores)"
    x-axis [eval.py, benchmark.py, optuna.py, benchmark_plots.py, train.py, run_experiments.py, qwen_core.py, data_clean.py, mlflow_tracking.py]
    y-axis "linhas" 0 --> 350
    bar [335, 294, 264, 247, 136, 122, 92, 73, 69]
```

## Atividade

| Data | Commits | O que mudou |
|---|---|---|
| 10/11/2026 | 1 | Importação inicial: 27 arquivos, 3.022 linhas |
| 11/11/2026 | 7 | 4 no `eval.py` (métricas) e 3 no README |

Todo o histórico cabe em dois dias. O arquivo mais alterado é o `eval.py` (5 de 8 commits).

## Commits de bots

Nenhum dos 8 commits tem coautoria de bot (`[bot]` no autor ou em `Co-authored-by`). Isso é um limite inferior: ferramentas de IA usadas no editor não deixam rastro no git.

## Complexidade

| Pasta | Linhas | Arquivos | Média por arquivo |
|---|---|---|---|
| `llm_ada/benchmark` | 541 | 2 | 270 |
| `llm_ada/hpo` | 455 | 3 | 152 |
| `llm_ada/avaliacao` | 335 | 1 | 335 |
| `llm_ada/treino` | 143 | 2 | 72 |
| `llm_ada/modelo` | 92 | 1 | 92 |
| `llm_ada/dados` | 73 | 1 | 73 |

A cadeia de imports mais longa é `avaliacao.eval` → `treino.train` → `benchmark.benchmark`, mais `modelo.qwen_core` → `dados.data_clean` dentro das funções.
