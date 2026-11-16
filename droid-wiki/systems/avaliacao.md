# Avaliação

Contribuidores ativos: perii, NevesSevenn

## Propósito

Compara o modelo base com o modelo fine-tunado nas mesmas perguntas. Para cada pergunta, gera a resposta dos dois modelos e calcula duas métricas para cada resposta: BERTScore e a nota de um LLM juiz. Tudo fica num CSV com base e QLoRA lado a lado.

Esta página cobre o fluxo do script. As métricas em si estão em [Métricas de avaliação](../features/metricas.md).

## Estrutura

```
llm_ada/avaliacao/
└── eval.py
    ├── BertScore                 classe da métrica BERTScore
    ├── LLMJudge                  classe do juiz via Ollama
    ├── constantes                RESULTS_PATH, CSV_PATH, BASE_PATH, EVAL_QUESTION_LIMIT, MAX_NEW_TOKENS, MODELO_JUIZ, FIELDS
    ├── load_remaining_examples   escolhe as perguntas
    ├── generate_responses        as duas rodadas
    ├── main                      linha de comando (--dry-run, --modelo)
    └── run_evaluation            validações, carregamento do modelo e chamada de generate_responses
```

## Principais partes

| Nome | Arquivo | O que faz |
|---|---|---|
| `load_remaining_examples(dataset_path, model_dir, eval_ratio)` | `llm_ada/avaliacao/eval.py:107` | Lê `seed.txt` e `comparisons.json` da pasta do modelo, refaz a divisão, confere as prévias e devolve até 300 perguntas depois delas |
| `generate_responses(...)` | `llm_ada/avaliacao/eval.py:130` | Roda as duas rodadas e grava os três arquivos |
| `run_evaluation(args, bench)` | `llm_ada/avaliacao/eval.py:263` | Resolve `--modelo`, valida, lê o base do `adapter_config.json`, checa CUDA e BF16 |
| `main()` | `llm_ada/avaliacao/eval.py:245` | Argumentos e benchmark |
| `FIELDS` | `llm_ada/avaliacao/eval.py:95` | As 19 colunas do CSV, na ordem |

## Como funciona

```mermaid
graph TD
    A[--modelo PASTA] --> B[load_remaining_examples]
    B -->|seed, prévias, até 300 perguntas| C{--dry-run?}
    C -->|sim| Z[imprime contagens e para]
    C -->|não| D[adapter_config.json: base_model_name_or_path]
    D --> E[checa arquivos de saída, CUDA, BF16]
    E --> F[generate_responses]
    F --> G[carrega BERTScore e LLMJudge]
    G --> H[Rodada 1: base 4 bits]
    H -->|por pergunta: gera, BERTScore, juiz, grava| I[eval_base_predictions.jsonl]
    H --> J[libera GPU]
    J --> K[Rodada 2: PASTA = base + adaptador]
    K -->|por pergunta: gera, BERTScore, juiz, grava| L[eval_comparisons.jsonl e .csv]
```

### Seleção das perguntas

`load_remaining_examples` reconstrói a parte de avaliação do treino com o seed salvo e verifica, para cada prévia em `comparisons.json`, se `seed`, `pergunta` e `resposta_dataset` batem com o exemplo na mesma posição. Se não baterem, para com um erro pedindo para conferir o dataset, `EVAL_RATIO` e `seed.txt`. Depois pula as prévias e pega até `EVAL_QUESTION_LIMIT = 300` perguntas. O conjunto de treino nunca entra.

### Rodada 1: base

Carrega o modelo de `base_model_name_or_path` em 4 bits, sem adaptador e sem `get_peft_model`. Para cada pergunta:

1. `generate_answer` com `max_new_tokens=160`, geração gulosa.
2. `BertScore.avaliar_pergunta` contra a resposta do dataset.
3. `LLMJudge.avaliar_pergunta` com pergunta, referência e resposta.
4. Grava a linha em `eval_base_predictions.jsonl` e dá `flush()`.

Os registros também ficam numa lista em memória para a rodada 2. No final, o modelo é apagado e `release_memory()` roda `gc.collect()` e `torch.cuda.empty_cache()`, mesmo se der erro.

### Rodada 2: QLoRA

Carrega a própria pasta do modelo com `FastLanguageModel.from_pretrained(str(model_dir))`. O Unsloth lê o `adapter_config.json` e monta base + adaptador. Repete as mesmas perguntas, na mesma ordem, calcula as mesmas métricas e completa cada registro. Só então grava a linha completa em `eval_comparisons.jsonl` e no CSV.

### A opção `--modelo`

Sem `--modelo`, a pasta é `OUTPUT_DIR` (`saida/qwen35-4b-medpt`), como no código original. Com `--modelo`, a pasta passada é usada para ler `seed.txt`, `comparisons.json` e o adaptador, e os três arquivos de resultado e o benchmark são gravados dentro dela. Veja [Avaliar outro modelo fine-tunado](../features/avaliar-outro-modelo.md).

## Integração

- Importa constantes de [Treino](treino.md), `load_data` de [Dados](dados.md) e `generate_answer` de [Modelo](modelo.md).
- `benchmark_run("eval", pasta)` mede as fases `dataset_selection`, `runtime_imports`, `base_model_loading`, `base_generation`, `qlora_model_loading`, `qlora_generation`, `results_saving` e `memory_release`. Cada resposta gerada é um step. O tempo do BERTScore e do juiz não está em nenhuma fase, só no tempo total. Veja [Benchmark](benchmark.md).
- Serviços externos: o modelo do BERTScore, baixado do Hugging Face, e o servidor local do Ollama.

## Comportamentos a conhecer

- `bert_score` e `ollama` são importados no topo. Sem eles, nem o `--dry-run` abre, e eles não estão no `requirements.txt`.
- `generate_responses` carrega o BERTScore e o juiz **antes** de conferir se os arquivos de saída existem. Esse custo é pago mesmo quando a execução vai parar por arquivo existente. Na prática, `run_evaluation` já faz a mesma checagem antes, então isso só aparece quando `generate_responses` é chamada direto (como nos testes).
- O BERTScore e o juiz rodam enquanto o Qwen ainda está na GPU.
- Não existe média nem resumo: a saída é uma linha por pergunta.
- Não existe retomada. Se parar no meio, mova os arquivos e rode de novo.

## Onde mexer

- Trocar ou adicionar métrica: as classes `BertScore` e `LLMJudge` seguem a mesma interface (`nome`, `escopo`, `avaliar_pergunta(row) -> dict`). Uma métrica nova precisa ser instanciada em `generate_responses`, chamada nas duas rodadas e ter colunas em `FIELDS`.
- Mudar o número de perguntas: `EVAL_QUESTION_LIMIT`.
- Mudar o juiz: `MODELO_JUIZ` e o prompt em `LLMJudge.avaliar_pergunta`.

## Arquivos principais

| Arquivo | Função |
|---|---|
| `llm_ada/avaliacao/eval.py` | Todo o fluxo de avaliação |
| `tests/test_eval.py` | 7 testes de seleção e das duas rodadas, com modelo falso |
| `tests/test_benchmark.py` | `test_eval_measures_both_rounds_and_keeps_failed_baseline` |
