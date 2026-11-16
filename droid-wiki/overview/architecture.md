# Arquitetura

O projeto é uma sequência de scripts que conversam por arquivos na pasta `saida/`. Não há banco de dados nem serviço em execução. O que liga o treino à avaliação são três arquivos que o treino grava: `seed.txt`, `comparisons.json` e o adaptador LoRA (`adapter_config.json` e pesos).

## Componentes

```mermaid
graph TD
    XLSX[dataset/dataset.xlsx] -->|read_examples, load_data| DADOS[llm_ada/dados]
    DADOS --> TREINO[llm_ada/treino/train.py]
    MODELO[llm_ada/modelo/qwen_core.py] --> TREINO
    TREINO -->|adaptador, seed.txt, comparisons.json| SAIDA[(saida/qwen35-4b-medpt)]
    SAIDA -->|--modelo| EVAL[llm_ada/avaliacao/eval.py]
    DADOS --> EVAL
    MODELO -->|generate_answer| EVAL
    EVAL -->|BERTScore| BERT[bert-base-multilingual-cased]
    EVAL -->|ollama.chat| JUIZ[Ollama: atla/selene-mini]
    EVAL -->|eval_comparisons.csv/jsonl| SAIDA
    BENCH[llm_ada/benchmark] -.->|mede fases| TREINO
    BENCH -.->|mede fases| EVAL
    HPO[llm_ada/hpo] -->|reusa load_model e load_data| MODELO
    HPO -->|trials, MLflow| HPOOUT[(saida/hpo)]
```

## Fluxo principal

```mermaid
sequenceDiagram
    participant U as Usuário
    participant T as treino.train
    participant S as saida/qwen35-4b-medpt
    participant E as avaliacao.eval
    participant O as Ollama
    U->>T: python -m llm_ada.treino.train
    T->>T: sorteia seed, divide 90/10, 3 prévias antes
    T->>T: SFTTrainer.train() (3 épocas)
    T->>S: adaptador, seed.txt, comparisons.json, métricas
    U->>E: python -m llm_ada.avaliacao.eval --modelo S
    E->>S: lê seed.txt e comparisons.json
    E->>E: refaz a divisão, pula as 3 prévias, até 300 perguntas
    E->>E: rodada 1: base 4 bits, gera + BERTScore + juiz
    E->>O: uma chamada por resposta
    E->>E: rodada 2: base + adaptador, gera + BERTScore + juiz
    E->>S: eval_base_predictions.jsonl, eval_comparisons.jsonl/csv
```

## Decisões de arquitetura

- **A divisão dos dados é refeita, não salva.** O treino grava só o seed. A avaliação chama `load_data` com o mesmo seed e o mesmo `EVAL_RATIO` e confere as prévias do `comparisons.json` para ter certeza de que a divisão bate. Detalhes em [Reprodutibilidade](../features/reprodutibilidade.md).
- **O Unsloth precisa ser importado primeiro.** `llm_ada/modelo/qwen_core.py` importa `unsloth` antes de `torch`. Por isso os outros módulos só importam `qwen_core` dentro das funções, depois de abrir uma fase de benchmark.
- **Imports pesados ficam dentro das funções.** `openpyxl`, `datasets`, `mlflow` e `optuna` são importados só quando usados, para que `--dry-run` e os testes rodem sem GPU. A exceção é `llm_ada/avaliacao/eval.py`, que importa `bert_score` e `ollama` no topo.
- **Os resultados nunca são sobrescritos.** A avaliação abre os arquivos com o modo `"x"` e o HPO recusa retomar um estudo cujo código ou dados mudaram.
- **Um processo por trial no HPO.** Cada trial roda em um subprocesso novo para começar do modelo base limpo e liberar a GPU no final.

## Tamanho por parte

```mermaid
xychart-beta horizontal
    title "Linhas de Python por pasta de llm_ada"
    x-axis [benchmark, hpo, avaliacao, treino, modelo, dados]
    y-axis "linhas" 0 --> 600
    bar [541, 455, 335, 143, 92, 73]
```

Os testes somam 704 linhas em `tests/`. Veja [Em números](../by-the-numbers.md).
