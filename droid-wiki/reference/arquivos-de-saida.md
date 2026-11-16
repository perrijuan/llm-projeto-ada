# Arquivos de saída

Tudo vai para `saida/`, que o `.gitignore` ignora.

## Treino: `saida/qwen35-4b-medpt/`

| Arquivo | Conteúdo |
|---|---|
| `adapter_config.json`, `adapter_model.safetensors` | O adaptador LoRA. `base_model_name_or_path` aponta para o base |
| tokenizer (`tokenizer.json` e afins) | Tokenizer salvo junto |
| `checkpoint-*/` | Último checkpoint (`save_total_limit=1`) |
| `train_results.json`, `eval_results.json`, `all_results.json` | Métricas do trainer |
| `seed.txt` | O seed da execução (sobrescrito a cada treino) |
| `comparisons.json` | Lista com `pergunta`, `resposta_inferencia`, `resposta_antes_do_fine_tuning`, `resposta_dataset`, `seed` |
| `comparisons.txt` | As mesmas prévias em texto legível |
| `benchmarks/train_*/` | `train.json`, `report.txt`, `assets/*.png` |

## Avaliação: dentro da pasta passada em `--modelo`

| Arquivo | Conteúdo |
|---|---|
| `eval_base_predictions.jsonl` | Rodada 1: uma linha por pergunta, só com os campos do base |
| `eval_comparisons.jsonl` | Rodada 2: uma linha completa por pergunta, colunas de `FIELDS` |
| `eval_comparisons.csv` | O mesmo, em CSV UTF-8 com BOM (abre direto no Excel) |
| `benchmarks/eval_*/` | `eval.json`, `report.txt`, `assets/*.png` |

### Colunas de `eval_comparisons.csv`

| Coluna | Tipo | Descrição |
|---|---|---|
| `indice_avaliacao` | int | Posição na parte de avaliação, a partir de 1, contando as prévias |
| `pergunta` | texto | Pergunta do dataset |
| `resposta_base` | texto | Resposta do base em 4 bits |
| `resposta_qlora` | texto | Resposta do base + adaptador |
| `resposta_dataset` | texto | Referência |
| `seed` | int | Seed do treino |
| `modelo_base` | texto | `base_model_name_or_path` |
| `quantizacao_bits` | int | Sempre 4 |
| `max_new_tokens` | int | 160 |
| `bert_p_base`, `bert_r_base`, `bert_f1_base` | float | BERTScore do base |
| `llm_score_base` | int 0-10 | Nota do juiz para o base (0 também em caso de erro) |
| `llm_justificativa_base` | texto | Justificativa ou mensagem de erro |
| `bert_p_qlora`, `bert_r_qlora`, `bert_f1_qlora` | float | BERTScore do QLoRA |
| `llm_score_qlora`, `llm_justificativa_qlora` | int, texto | Juiz para o QLoRA |

Nenhum dos três arquivos é sobrescrito. Veja [Métricas](../features/metricas.md) para interpretar os números.

## HPO: `saida/hpo/`

| Caminho | Conteúdo |
|---|---|
| `optuna.db` | Estudos do Optuna (SQLite) |
| `mlflow.db`, `mlartifacts/` | Rastreamento do MLflow |
| `<estudo>/study_config.json` | Assinatura do estudo |
| `<estudo>/trial_NNNN/` | `trial_config.json`, `worker.log`, `adapter/`, `seed.txt`, `history.json`, `result.json`, `train_results.json` |
| `<estudo>/trials.csv`, `best_params.json`, `best_trial.json` | Resumo e vencedor |
| `<estudo>/*.html`, `param_importances.json` | Gráficos e importância (com 2+ trials concluídos) |
