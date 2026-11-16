# Modelo

Contribuidores ativos: perii

## Propósito

Concentra tudo o que toca o Unsloth: carregar o Qwen em 4 bits, aplicar o LoRA para treino e gerar respostas. É o único módulo que importa `unsloth` no topo.

## Estrutura

```
llm_ada/modelo/
└── qwen_core.py
```

## Principais funções

| Função | Arquivo | O que faz |
|---|---|---|
| `load_model(model_name, max_length, seed)` | `llm_ada/modelo/qwen_core.py` | Exige CUDA e BF16, carrega em 4 bits com `text_only=True` e aplica `get_peft_model` |
| `generate_answer(model, tokenizer, question, max_new_tokens=160)` | `llm_ada/modelo/qwen_core.py` | Gera uma resposta gulosa (`do_sample=False`) e devolve só os tokens novos |
| `generate_previews(model, tokenizer, examples)` | `llm_ada/modelo/qwen_core.py` | Coloca o modelo em modo inferência e responde a uma lista de exemplos |
| `_ensure_generation_architecture` | `llm_ada/modelo/qwen_core.py` | Preenche `config.architectures` quando o carregamento `text_only` deixa vazio |

## Configuração do LoRA

Fixa no código, em `load_model`:

| Parâmetro | Valor |
|---|---|
| `r` | 12 (com o comentário "adaptar para a rtx 5090") |
| `lora_alpha` | 12 |
| `lora_dropout` | 0 |
| `target_modules` | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| `use_gradient_checkpointing` | `"unsloth"` |
| `random_state` | o seed da execução |

## Integração

- [Treino](treino.md) e [HPO](hpo.md) usam `load_model`, que já devolve o modelo com LoRA pronto para treinar.
- [Avaliação](avaliacao.md) **não** usa `load_model`. Ela chama `FastLanguageModel.from_pretrained` direto, sem `get_peft_model`, porque precisa do base puro na rodada 1 e do adaptador já treinado na rodada 2. Só reaproveita `generate_answer`.

## Onde mexer

Mudanças de rank, alpha ou camadas do LoRA ficam em `load_model`. Mudanças na geração (amostragem, `max_new_tokens`) ficam em `generate_answer`, mas a avaliação passa `max_new_tokens=MAX_NEW_TOKENS` explicitamente. Qualquer mudança aqui altera o hash do estudo do HPO.

## Arquivos principais

| Arquivo | Função |
|---|---|
| `llm_ada/modelo/qwen_core.py` | Carregamento, LoRA e geração |
