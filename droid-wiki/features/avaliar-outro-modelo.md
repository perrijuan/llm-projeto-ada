# Avaliar outro modelo fine-tunado

Contribuidores ativos: perii

## Propósito

Rodar a avaliação sobre qualquer pasta de saída de treino, não só a padrão. A opção `--modelo` foi adicionada na árvore de trabalho local (ainda sem commit) e só muda a entrada: a lógica de geração e das métricas é a mesma.

## Uso

```bash
python -m llm_ada.avaliacao.eval                               # mesmo que --modelo saida/qwen35-4b-medpt
python -m llm_ada.avaliacao.eval --modelo /caminho/outro-run
python -m llm_ada.avaliacao.eval --modelo /caminho/outro-run --dry-run
```

## O que a pasta precisa ter

| Arquivo | Para que serve |
|---|---|
| `seed.txt` | Refazer a divisão treino/avaliação |
| `comparisons.json` | Saber quantas prévias pular e conferir que a divisão bate |
| `adapter_config.json` | Saber qual é o modelo base (`base_model_name_or_path`) |
| pesos do adaptador (`adapter_model.safetensors`) | Rodada 2 |

Uma pasta gerada por `python -m llm_ada.treino.train` já tem tudo isso. O dataset e o `EVAL_RATIO` também precisam ser os mesmos do treino.

## Onde os resultados ficam

Dentro da pasta passada em `--modelo`: `eval_base_predictions.jsonl`, `eval_comparisons.jsonl`, `eval_comparisons.csv` e `benchmarks/eval_*`. Assim cada modelo guarda a própria avaliação e um segundo modelo não esbarra no "O resultado já existe" do primeiro.

## Pastas do HPO

Uma pasta de trial do HPO (`saida/hpo/<estudo>/trial_NNNN/`) tem `seed.txt`, mas o adaptador fica na subpasta `adapter/` e não há `comparisons.json`. Ela não funciona direto com `--modelo`. Para avaliar um trial, crie uma pasta com o conteúdo de `adapter/`, o `seed.txt` do trial e um `comparisons.json` com as 3 prévias da divisão daquele seed, ou reveja a [Avaliação](../systems/avaliacao.md) para aceitar esse formato.

## Como foi implementado

Em `llm_ada/avaliacao/eval.py`, `main` ganhou o argumento `--modelo` (padrão `OUTPUT_DIR`), e `run_evaluation` usa essa pasta no lugar de `OUTPUT_DIR` para ler os arquivos e para montar `results_path`, `csv_path` e `base_path`, que são repassados a `generate_responses`. O `benchmark_run` também recebe essa pasta.
