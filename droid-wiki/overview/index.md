# llm-projeto-ada

O projeto faz fine-tuning do `unsloth/Qwen3.5-4B` com QLoRA sobre um dataset médico de perguntas e respostas em português (um Excel local) e depois mede se o modelo treinado responde melhor que o modelo base. É um projeto educacional: o README avisa que o resultado não valida o modelo para uso clínico.

O código está no pacote `llm_ada/`, dividido em seis partes:

| Parte | O que faz | Página |
|---|---|---|
| Dados | Lê o Excel, divide treino e avaliação, monta o chat template | [Dados](../systems/dados.md) |
| Modelo | Carrega o Qwen em 4 bits, aplica o LoRA, gera respostas | [Modelo](../systems/modelo.md) |
| Treino | Roda o `SFTTrainer` e grava o adaptador | [Treino](../systems/treino.md) |
| Avaliação | Gera respostas do base e do QLoRA e calcula BERTScore e nota do juiz | [Avaliação](../systems/avaliacao.md) |
| Benchmark | Mede o tempo de cada etapa do treino e da avaliação | [Benchmark](../systems/benchmark.md) |
| HPO | Busca hiperparâmetros com Optuna e registra tudo no MLflow | [HPO](../systems/hpo.md) |

## Quem usa

Quem treina e avalia o modelo numa máquina com GPU NVIDIA (CUDA e BF16). Não existe serviço, API ou interface: tudo roda pela linha de comando com `python -m`.

## Links rápidos

- [Arquitetura](architecture.md): como as partes se ligam
- [Primeiros passos](getting-started.md): instalar, treinar, avaliar
- [Métricas de avaliação](../features/metricas.md): BERTScore e LLM como juiz, em detalhe
- [Avaliar outro modelo fine-tunado](../features/avaliar-outro-modelo.md): a opção `--modelo`
- [Arquivos de saída](../reference/arquivos-de-saida.md): tudo o que fica em `saida/`
- [Oportunidades de limpeza](../cleanup-opportunities.md): problemas conhecidos

## Estado deste wiki

O wiki descreve a árvore de trabalho do clone local no branch `eval-duas-etapas`. Ela tem mudanças ainda sem commit em cima do commit `a06c78e` do GitHub: o código foi movido para o pacote `llm_ada/` e o `eval.py` ganhou a opção `--modelo`. No GitHub, os arquivos ainda estão soltos na raiz.
