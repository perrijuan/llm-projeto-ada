# Testes

## Como rodar

```bash
python3 -m unittest discover -s tests -v
```

Usa só `unittest` da biblioteca padrão. Nenhum teste precisa de GPU, Unsloth ou download de modelo.

## O que existe

| Arquivo | Testes | O que cobre | Precisa de |
|---|---|---|---|
| `tests/test_data_clean.py` | 5 | Leitura, divisão, mesmo prompt em treino e inferência | `openpyxl`, `datasets` |
| `tests/test_eval.py` | 7 | Seleção das perguntas, as duas rodadas, falhas e não sobrescrever | `bert_score` e `ollama` instalados ou simulados |
| `tests/test_benchmark.py` | 6 | Fases, steps, trainer, rodadas do eval, relatórios | `matplotlib` |
| `tests/test_optuna_training.py` | 4 | Import do optuna, config de treino, estudo persistente | `optuna`, `mlflow` (senão pula) |
| `tests/test_experiments.py` | 5 | Orçamento, retomada, melhor trial, CLI | 3 pulam sem `optuna`/`mlflow` |
| `tests/test_mlflow_tracking.py` | 2 | Run filho, snapshots, falha no empacotamento | `mlflow` (senão pula) |

Total: 29 testes. Sem `requirements-hpo.txt`, 9 são pulados.

## Padrões

- **Modelo falso.** Funções que usam o modelo recebem `load_model`, `generate_answer` e `release_memory` como parâmetros, e os testes passam funções simples que registram as chamadas.
- **`unittest.mock.patch`** nos caminhos completos dos módulos, por exemplo `patch("llm_ada.avaliacao.eval.load_data")`.
- **Pastas temporárias** com `tempfile.TemporaryDirectory()` para os arquivos de saída.

## Simular as métricas

`llm_ada/avaliacao/eval.py` importa `bert_score` e `ollama` no topo. Sem eles instalados, `tests/test_eval.py` nem importa. Para rodar sem instalar, crie módulos falsos antes do import:

```python
import sys, types
bs = types.ModuleType("bert_score"); bs.BERTScorer = object
sys.modules["bert_score"] = bs
sys.modules["ollama"] = types.ModuleType("ollama")
```

## Falha conhecida

`test_limits_selection_to_ten_questions_after_previews` em `tests/test_eval.py` espera no máximo 10 perguntas, mas `EVAL_QUESTION_LIMIT` é 300 desde o primeiro commit. Resultado: `AssertionError: 22 != 10`. Falta decidir se o teste vai para 300 ou o código volta para 10.

## O que não tem teste

- As classes `BertScore` e `LLMJudge` (o tratamento de erro do juiz, `int(nota)`, respostas vazias).
- O formato das colunas de métricas no CSV.
- A opção `--modelo`.
