# Glossário

| Termo | Significado neste projeto |
|---|---|
| Modelo base | `unsloth/Qwen3.5-4B` carregado em 4 bits, sem adaptador. Na avaliação, vem do campo `base_model_name_or_path` do `adapter_config.json`. |
| QLoRA | Treino de um adaptador LoRA sobre o modelo quantizado em 4 bits. No CSV, "qlora" significa base + adaptador treinado. |
| Adaptador | Os pesos LoRA gravados pelo treino na pasta de saída. Não é um modelo completo: precisa do base. |
| Pasta de saída / pasta do modelo | `saida/qwen35-4b-medpt` por padrão (`OUTPUT_DIR`). É o que se passa em `--modelo`. |
| Prévias | As 3 primeiras perguntas da parte de avaliação (`PREVIEW_COUNT`). O treino responde a elas antes e depois do fine-tuning e grava em `comparisons.json`. A avaliação pula essas perguntas. |
| `indice_avaliacao` | Posição da pergunta na parte de avaliação, contando a partir de 1 e incluindo as prévias. A primeira pergunta avaliada tem índice 4. |
| Seed | Inteiro sorteado por execução de treino (`SEED = None`), gravado em `seed.txt`. Define a divisão dos dados, a inicialização do LoRA e o trainer. |
| Rodada | Uma passada da avaliação sobre todas as perguntas: rodada 1 com o base, rodada 2 com o QLoRA. |
| BERTScore | Similaridade de significado entre a resposta e a referência, por embeddings de token. Gera P, R e F1. Ver [Métricas](../features/metricas.md). |
| LLM como juiz (LLM as a Judge) | Um segundo modelo (`atla/selene-mini`, via Ollama) que dá uma nota de 0 a 10 e uma justificativa. |
| Selene Mini | `atla/selene-mini`, um Llama 3.1 8B ajustado para avaliar respostas. Roda local no Ollama. |
| Unsloth | Biblioteca que acelera o carregamento e o treino LoRA. Precisa ser importada antes de `torch`. |
| Microbatch | A unidade de "step" do benchmark de treino: uma chamada a `training_step`, não uma atualização do otimizador. |
| Fase (benchmark) | Um bloco cronometrado com `bench.phase(nome)`. Fases podem se sobrepor. |
| Trial / estudo | No HPO, um trial é um treino completo com um conjunto de hiperparâmetros. Um estudo é o conjunto de trials, salvo em `optuna.db`. |
| Assinatura do estudo | `study_config.json`: hashes do código e do dataset. Impede retomar um estudo depois de mudanças. |
| `--dry-run` | Opção que só confere dados e plano, sem carregar modelo nem criar arquivos de resultado. |
