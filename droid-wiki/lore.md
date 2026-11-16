# História

## Eras

### Importação inicial (10/11/2026)

O projeto chegou ao GitHub num único commit (`e03ca5e`, "Projeto LLM ADA: treino, avaliação e HPO"), com 27 arquivos e 3.022 linhas. Já vinha completo: treino, avaliação em duas rodadas, benchmark, HPO com Optuna e MLflow, e testes. O código é uma adaptação do tutorial da DataCamp de fine-tuning do Qwen 3.6, ajustado para o `unsloth/Qwen3.5-4B`.

Nessa versão, o `eval.py` só gerava e salvava as respostas, sem nenhuma métrica. O `EVAL_QUESTION_LIMIT` já era 300, apesar de o README e o teste falarem em 10. Isso parece ter vindo de um ajuste feito antes do commit inicial.

### Métricas no eval (11/11/2026)

Em uma tarde, quatro commits no `eval.py`:

- **14:52 (`d3f4ed7`):** chega a classe `BertScore`, com `lang='pt'`.
- **15:44 (`a49ebef`):** chega o `LLMJudge` com o Ollama e o `atla/selene-mini`, as chamadas das duas métricas nas duas rodadas e as 10 colunas novas no CSV.
- **16:27 e 16:32 (`706f03f`, `a06c78e`):** só comentários (`# <-- NOVO IMPORT`, `# <-- NOVAS COLUNAS ABAIXO`).

Entre eles, três commits no README (16:07 e 16:08) adicionaram a seção "Avaliação de Métricas". O texto diz que `bert-score` e `ollama` foram incluídos no `requirements.txt`, o que não aconteceu.

### Reorganização local (novembro de 2026, sem commit)

Na árvore de trabalho local, no branch `eval-duas-etapas`:

- O `eval.py` ganhou a opção `--modelo`, para avaliar qualquer pasta de fine-tuning.
- Os arquivos da raiz foram movidos com `git mv` para o pacote `llm_ada/` (dados, modelo, treino, avaliacao, benchmark, hpo) e a documentação para `docs/`. Os comandos passaram a ser `python -m llm_ada....`.

Uma tentativa anterior de separar o eval em duas etapas (gerar e avaliar) foi desfeita, para não mudar a lógica do eval. Ela está guardada em `eval-duas-etapas.patch`, fora do repositório.

## Partes mais estáveis

`data_clean.py`, `qwen_core.py` e `train.py` não mudaram desde a importação, fora os imports da reorganização.

## Funcionalidades antigas

- O benchmark ainda aceita JSONs antigos de geração com prefill, decode e TTFT (`render_run` e `_save_generation_pngs`). O README diz que o código atual não mede essas fronteiras. Parece sobra de uma versão anterior do benchmark, voltada a inferência.
- O README cita `requiriments.txt` (com erro de grafia) como nome que "também continua funcionando", mas esse arquivo não existe no repositório.

## Crescimento

| Quando | O quê |
|---|---|
| 10/11/2026 | Treino, avaliação, benchmark, HPO e testes |
| 11/11/2026 | BERTScore e LLM juiz |
| 11/2026 (local) | `--modelo` e o pacote `llm_ada/` |
