# Reprodutibilidade

Contribuidores ativos: perii

## Propósito

Garantir que a avaliação use exatamente as perguntas que o treino deixou de fora, sem salvar a divisão dos dados em disco.

## Como funciona

```mermaid
graph TD
    S[SEED = None] -->|secrets.randbelow 2^32| SEED[seed]
    SEED -->|seed.txt| PASTA[(pasta de saída)]
    SEED --> SPLIT[load_data: train_test_split]
    SEED --> LORA[get_peft_model random_state]
    SEED --> TR[SFTConfig seed e data_seed]
    SPLIT -->|3 primeiras de avaliação| PREV[comparisons.json]
    PREV --> PASTA
    PASTA -->|seed.txt| E[eval: load_data de novo]
    PASTA -->|comparisons.json| CHECK{prévias batem?}
    E --> CHECK
    CHECK -->|não| ERRO[ValueError]
    CHECK -->|sim| SEL[pula as prévias, até 300 perguntas]
```

1. O treino sorteia um seed (ou usa `SEED`, se for um inteiro), imprime e grava em `seed.txt`.
2. O mesmo seed controla a divisão, a inicialização do LoRA e o trainer.
3. A avaliação lê `seed.txt` e chama `load_data` de novo. Como `train_test_split` é determinístico dado o seed, a parte de avaliação sai igual.
4. Para não confiar só nisso, ela compara `seed`, `pergunta` e `resposta_dataset` de cada prévia com o exemplo na mesma posição.

## O que quebra a reprodução

- Mudar o `dataset.xlsx` (linhas novas, ordem diferente, texto editado).
- Mudar `EVAL_RATIO` em `llm_ada/treino/train.py`.
- Treinar de novo na mesma pasta: `seed.txt` é sobrescrito a cada treino.

Resultados idênticos também dependem do hardware e das versões das bibliotecas, como o README avisa. A geração é gulosa (`do_sample=False`), mas o juiz no Ollama não tem seed fixo.

## No HPO

O HPO usa seed fixo (`--seed`, padrão 42 ou 8565324) e guarda a assinatura em `study_config.json` com hashes do dataset e do código. Veja [HPO](../systems/hpo.md).
