# Métricas de avaliação

Contribuidores ativos: NevesSevenn, perii

## Propósito

Dar um número para "a resposta do modelo está certa?". O `eval.py` calcula duas métricas para cada resposta, do base e do QLoRA, sempre comparando com a resposta do dataset. As duas foram adicionadas em 11/11/2026 (commits `d3f4ed7` e `a49ebef`).

## As duas métricas

| | BERTScore | LLM como juiz |
|---|---|---|
| Classe | `BertScore` em `llm_ada/avaliacao/eval.py:19` | `LLMJudge` em `llm_ada/avaliacao/eval.py:34` |
| O que mede | Sobreposição de significado, token a token | Correção dos fatos, segundo outro modelo |
| Modelo | `BERTScorer(lang='pt')`, que usa `bert-base-multilingual-cased` | `atla/selene-mini` no Ollama local |
| Entrada | resposta e referência | pergunta, referência e resposta |
| Saída | `bert_p`, `bert_r`, `bert_f1` (floats) | `llm_score` (inteiro 0 a 10), `llm_justificativa` (texto) |
| Colunas no CSV | `bert_p_base`, `bert_r_base`, `bert_f1_base`, e o mesmo com `_qlora` | `llm_score_base`, `llm_justificativa_base`, e o mesmo com `_qlora` |

As duas classes seguem a mesma interface: atributos `nome` e `escopo = 'pergunta'` e o método `avaliar_pergunta(row) -> dict`. O `row` usa as chaves `prediction`, `reference` e, no juiz, `question`.

## BERTScore

```mermaid
graph LR
    P[resposta gerada] -->|tokens + embeddings| M[bert-base-multilingual-cased]
    R[resposta do dataset] -->|tokens + embeddings| M
    M -->|similaridade de cosseno, melhor par por token| S[P, R, F1]
```

- **P (precisão):** quanto de cada token da resposta encontra um token parecido na referência. Alta quando a resposta não inventa.
- **R (revocação):** quanto da referência foi coberto pela resposta. Alta quando a resposta não omite.
- **F1:** média harmônica dos dois. É o número que normalmente se compara.

Detalhes da implementação:

- Resposta ou referência vazia dá 0.0 nas três, sem chamar o modelo.
- Uma chamada `scorer.score([pred], [ref])` por resposta, ou seja, sem lote.
- Sem `rescale_with_baseline`. Os valores ficam concentrados numa faixa alta e estreita (tipicamente 0,6 a 0,9), então diferenças pequenas podem ser relevantes, e o valor absoluto não é intuitivo.
- Respostas são cortadas em 160 tokens novos (`MAX_NEW_TOKENS`). Respostas de referência longas tendem a ter revocação menor por causa disso.

## LLM como juiz

```mermaid
sequenceDiagram
    participant E as LLMJudge.avaliar_pergunta
    participant O as Ollama (atla/selene-mini)
    E->>E: resposta ou referência vazia? retorna 0
    E->>O: ollama.chat(system + prompt, format='json')
    O-->>E: {"nota": ..., "justificativa": ...}
    E->>E: json.loads, int(nota)
    Note over E: qualquer exceção vira nota 0 com a mensagem do erro
```

O prompt, em português, pede ao juiz para avaliar "respostas médicas" numa escala de 0 a 10:

- 0: contradição ou erro essencial
- 5: parcialmente correta com omissões relevantes
- 10: equivalência nos fatos essenciais

Pede só um JSON com `nota` (inteiro) e `justificativa`. A mensagem de sistema reforça "estritamente JSON válido", e `format='json'` faz o Ollama restringir a saída a JSON.

Detalhes da implementação:

- `int(resultado.get('nota', 0))` corta decimais (7.5 vira 7). Uma nota como `"8/10"` gera exceção e vira 0.
- Qualquer erro (Ollama desligado, modelo não baixado, JSON inválido) vira `llm_score = 0` com `"Erro na chamada do Ollama: ..."` na justificativa. Esse 0 não se distingue de uma resposta realmente errada sem olhar a justificativa.
- Não há temperatura fixa nem seed no `ollama.chat`. Notas podem variar entre execuções.
- O juiz roda local, então as perguntas e respostas não saem da máquina.

## Como ler os resultados

O script não calcula médias. Para comparar os modelos, abra o CSV e compare as colunas por pergunta ou faça as médias à parte. Antes de fazer médias do `llm_score`, filtre as linhas cuja justificativa começa com "Erro na chamada do Ollama", ou elas puxam a média para baixo.

```python
import pandas as pd
df = pd.read_csv("saida/qwen35-4b-medpt/eval_comparisons.csv", encoding="utf-8-sig")
ok = ~df.llm_justificativa_base.str.startswith("Erro") & ~df.llm_justificativa_qlora.str.startswith("Erro")
print(df[["bert_f1_base", "bert_f1_qlora"]].mean())
print(df.loc[ok, ["llm_score_base", "llm_score_qlora"]].mean())
print((df.bert_f1_qlora > df.bert_f1_base).mean())   # fração de perguntas em que o QLoRA ganhou
```

## Integração

Instanciadas uma vez em `generate_responses` e chamadas logo depois de cada geração, nas duas rodadas. Veja [Avaliação](../systems/avaliacao.md). Problemas e melhorias possíveis estão em [Oportunidades de limpeza](../cleanup-opportunities.md).

## Onde mexer

Para uma métrica nova, crie uma classe com a mesma interface, instancie em `generate_responses`, chame nas duas rodadas e adicione as colunas em `FIELDS`. Para mudar o juiz, troque `MODELO_JUIZ` e o prompt em `LLMJudge.avaliar_pergunta`.

## Arquivos principais

| Arquivo | Função |
|---|---|
| `llm_ada/avaliacao/eval.py` | `BertScore`, `LLMJudge`, `FIELDS` e as chamadas |
