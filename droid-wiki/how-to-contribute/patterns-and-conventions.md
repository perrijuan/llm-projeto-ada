# Padrões e convenções

## Idioma

Mensagens, nomes de campos dos arquivos de saída e docstrings novas estão em português (`pergunta`, `resposta_qlora`, `avaliar_pergunta`). Partes mais antigas (`llm_ada/benchmark/benchmark.py`, `llm_ada/hpo/run_experiments.py`) usam inglês nas docstrings e em parte das mensagens.

## Ordem de imports

`unsloth` precisa vir antes de `torch`, `transformers`, `peft` e `trl`. Por isso:

- `llm_ada/modelo/qwen_core.py` é o único módulo que importa `unsloth` no topo.
- `llm_ada/treino/train.py`, `llm_ada/avaliacao/eval.py` e `llm_ada/hpo/optuna.py` importam `qwen_core` dentro das funções, antes de `torch`.
- `cuda_synchronize` em `llm_ada/benchmark/benchmark.py` usa `sys.modules.get('torch')` para não importar o torch cedo demais.

## Imports preguiçosos

Dependências pesadas ou opcionais (`openpyxl`, `datasets`, `mlflow`, `optuna`, `matplotlib` nos relatórios) são importadas dentro das funções. Isso permite `--dry-run` e testes sem GPU. Exceção conhecida: `bert_score` e `ollama` no topo de `llm_ada/avaliacao/eval.py`.

## Nunca sobrescrever resultados

- Avaliação: confere se os arquivos existem e abre com `open("x")`, que falha se o arquivo já existir.
- HPO: `trial_dir.mkdir(exist_ok=False)` e a assinatura em `study_config.json`.
- Benchmark: cada execução cria uma pasta com data e um id aleatório.

## Gravação linha a linha

A avaliação grava e chama `flush()` depois de cada resposta. Uma interrupção não perde o que já foi feito, mas também não há retomada: é preciso mover os arquivos e rodar de novo.

## Injeção de dependências para testar

`generate_responses` recebe `load_model`, `generate_answer` e `release_memory` como parâmetros. Os testes passam versões falsas e verificam a ordem das rodadas sem GPU. Siga o mesmo padrão ao criar funções que usam o modelo.

## Tratamento de erros

- Erros de configuração (CUDA ausente, colunas erradas no Excel, prévias que não batem) viram `RuntimeError` ou `ValueError` com mensagem em português e param o script.
- O juiz é a exceção: qualquer erro vira nota 0 com a mensagem na justificativa. Veja [Métricas](../features/metricas.md).
- No HPO, a falha de um trial vira `TrialExecutionError`, que o Optuna registra sem parar os outros trials.

## Constantes no topo do arquivo

Configuração fica em constantes de módulo, não em arquivos de config: `MODEL_ID`, `EVAL_RATIO`, `MAX_LENGTH`, `SEED` em `llm_ada/treino/train.py`; `EVAL_QUESTION_LIMIT`, `MAX_NEW_TOKENS`, `MODELO_JUIZ` em `llm_ada/avaliacao/eval.py`. Veja [Configuração](../reference/configuracao.md).

## Caminhos

Os caminhos padrão são calculados a partir do arquivo (`Path(__file__).resolve().parents[2]`), então `dataset/` e `saida/` ficam sempre na raiz do repositório, de onde quer que o comando seja chamado.
