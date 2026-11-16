# Sistemas

Cada pasta de `llm_ada/` é um sistema. As dependências entre eles vão em uma direção só: `dados` e `modelo` são a base, `treino`, `avaliacao` e `hpo` usam essa base, e `benchmark` mede o treino e a avaliação.

```mermaid
graph LR
    dados --> modelo
    dados --> treino
    modelo --> treino
    benchmark --> treino
    treino -->|constantes| avaliacao
    dados --> avaliacao
    modelo --> avaliacao
    benchmark --> avaliacao
    treino -->|constantes| hpo
    dados --> hpo
    modelo --> hpo
```

| Sistema | Pasta | Linhas | Página |
|---|---|---|---|
| Dados | `llm_ada/dados/` | 73 | [Dados](dados.md) |
| Modelo | `llm_ada/modelo/` | 92 | [Modelo](modelo.md) |
| Treino | `llm_ada/treino/` | 143 | [Treino](treino.md) |
| Avaliação | `llm_ada/avaliacao/` | 335 | [Avaliação](avaliacao.md) |
| Benchmark | `llm_ada/benchmark/` | 541 | [Benchmark](benchmark.md) |
| HPO | `llm_ada/hpo/` | 455 | [HPO](hpo.md) |

A avaliação e o HPO importam constantes (`DATASET_PATH`, `EVAL_RATIO`, `MAX_LENGTH`, `OUTPUT_DIR`, `MODEL_ID`) de `llm_ada/treino/train.py`. Importar `train.py` é barato porque ele só importa `benchmark` no topo.
