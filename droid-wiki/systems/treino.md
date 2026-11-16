# Treino

Contribuidores ativos: perii

## Propósito

Faz o fine-tuning QLoRA e deixa na pasta de saída tudo o que a avaliação precisa: o adaptador, o tokenizer, o seed e as prévias.

## Estrutura

```
llm_ada/treino/
├── train.py      constantes e run_training
└── unslooth.py   entrada alternativa que só chama train.main
```

## Como funciona

```mermaid
graph TD
    A[seed: sorteado ou SEED] -->|grava seed.txt| B[load_data 90/10]
    B --> C[load_model: 4 bits + LoRA]
    C --> D[3 prévias antes]
    D --> E[SFTTrainer.train]
    E --> F[save_model + tokenizer + métricas]
    F --> G[trainer.evaluate]
    G --> H[3 prévias depois]
    H --> I[comparisons.json e comparisons.txt]
```

Hiperparâmetros fixos no `SFTConfig` de `run_training`:

| Parâmetro | Valor |
|---|---|
| batch por dispositivo | 1 (treino e avaliação) |
| `gradient_accumulation_steps` | 4 |
| `num_train_epochs` | 3 |
| `learning_rate` | 2e-4 |
| `warmup_ratio` | 0.05 |
| `optim` | `adamw_8bit` |
| `eval_strategy` / `save_strategy` | `epoch` |
| `save_total_limit` | 1 |
| `max_length` | 768 (`MAX_LENGTH`) |
| `packing` | `False` |

A perda é calculada sobre a conversa inteira (pergunta e resposta), como no tutorial de origem. O README ainda diz "treina uma época", mas o código usa 3.

## Arquivos gravados

Em `OUTPUT_DIR` (`saida/qwen35-4b-medpt`): adaptador LoRA e `adapter_config.json`, tokenizer, um checkpoint, `train_results.json`, `eval_results.json`, `seed.txt`, `comparisons.json`, `comparisons.txt` e a pasta `benchmarks/train_*`. Detalhes em [Arquivos de saída](../reference/arquivos-de-saida.md).

## Integração

- Usa [Dados](dados.md) e [Modelo](modelo.md).
- `main()` envolve tudo em `benchmark_run("train", OUTPUT_DIR)` e `instrument_trainer` cronometra `training_step`, `prediction_step`, `evaluate` e `_save_checkpoint`. Veja [Benchmark](benchmark.md).
- [Avaliação](avaliacao.md) e [HPO](hpo.md) importam as constantes do topo do arquivo.

## Onde mexer

Mude as constantes do topo para trocar modelo, dataset, proporção ou pasta de saída. Os hiperparâmetros ficam no `SFTConfig`. Atenção: mudar `EVAL_RATIO` ou o dataset depois de treinar faz a avaliação recusar a pasta, porque as prévias deixam de bater.

## Arquivos principais

| Arquivo | Função |
|---|---|
| `llm_ada/treino/train.py` | Constantes e fluxo de treino |
| `llm_ada/treino/unslooth.py` | Entrada alternativa (o nome tem um "o" a mais de propósito; o pacote é `unsloth`) |
| `tests/test_benchmark.py` | `test_train_entrypoint_uses_real_benchmark_with_mocked_model` roda `run_training` com modelo falso |
