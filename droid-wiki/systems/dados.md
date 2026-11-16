# Dados

Contribuidores ativos: perii

## Propósito

Lê o Excel de perguntas e respostas, divide em treino e avaliação e transforma cada exemplo em texto no chat template do Qwen. É a parte mais simples e a mais reutilizada: treino, avaliação e HPO dependem dela.

## Estrutura

```
llm_ada/dados/
└── data_clean.py
```

## Principais funções

| Função | Arquivo | O que faz |
|---|---|---|
| `clean_text` | `llm_ada/dados/data_clean.py` | Tira espaços das pontas; valores que não são texto viram `""` |
| `read_examples` | `llm_ada/dados/data_clean.py` | Lê a primeira aba com `openpyxl`, exige as colunas `question` e `answer` e descarta linhas com algum dos dois vazio |
| `load_data` | `llm_ada/dados/data_clean.py` | Divide com `Dataset.train_test_split(test_size=eval_size, seed=seed)` |
| `make_messages` | `llm_ada/dados/data_clean.py` | Monta a conversa só com a pergunta como `user`, sem prompt de sistema |
| `format_example` / `format_dataset` | `llm_ada/dados/data_clean.py` | Acrescenta a resposta como `assistant` e aplica o template com `enable_thinking=False` |

## Como funciona

1. `read_examples` devolve uma lista de `{"Question", "Answer"}`. Repare na mudança de nome: a planilha usa `question`/`answer` em minúsculas e o código usa `Question`/`Answer`.
2. `load_data` calcula `eval_size = min(n - 1, max(1, round(n * eval_ratio)))`. Com `EVAL_RATIO = 0.10`, uma planilha de 1.000 pares dá 100 de avaliação. Sempre sobra pelo menos um exemplo em cada lado.
3. A divisão depende só de três coisas: o conteúdo da planilha, `eval_ratio` e `seed`. É por isso que a avaliação consegue refazê-la. Veja [Reprodutibilidade](../features/reprodutibilidade.md).
4. No treino, `format_dataset` gera o campo `text` com `add_generation_prompt=False`. Na geração, `generate_answer` usa a mesma `make_messages` com `add_generation_prompt=True`. Assim treino e inferência usam o mesmo prompt, e o teste `test_training_uses_the_same_prompt_as_inference` garante isso.

## Integração

- Chamado por [Treino](treino.md), [Avaliação](avaliacao.md) (`load_remaining_examples`) e [HPO](hpo.md) (`run_worker`).
- `make_messages` é usado por [Modelo](modelo.md) em `generate_answer`.

## Onde mexer

Para mudar o formato da planilha, altere `read_examples`. Para adicionar prompt de sistema, altere `make_messages`. Isso muda treino e inferência juntos, o que é o desejado, mas também muda os hashes do HPO e quebra a comparação com modelos já treinados.

## Arquivos principais

| Arquivo | Função |
|---|---|
| `llm_ada/dados/data_clean.py` | Leitura, divisão e template |
| `tests/test_data_clean.py` | 5 testes: valores vazios, parágrafos, tamanho da divisão, mesmo prompt, `eval_ratio` inválido |
| `dataset/README.md` | Instruções para colocar o `dataset.xlsx` |
