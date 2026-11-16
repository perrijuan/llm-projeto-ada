# Curiosidades

- **O arquivo com nome errado de propósito.** `llm_ada/treino/unslooth.py` tem um "o" a mais. A docstring explica: "Entrada alternativa; o pacote oficial se chama 'unsloth'". Ele só chama `train.main()`.
- **O arquivo que esconde a biblioteca.** `llm_ada/hpo/optuna.py` tem o mesmo nome do pacote `optuna`. Para não importar a si mesmo, `import_optuna()` tira a própria pasta do `sys.path` antes de importar, e `run_experiments.py` carrega o arquivo por caminho com `importlib`.
- **O limite que nunca foi 10.** README e teste dizem que o eval usa 10 perguntas. O código já tinha `EVAL_QUESTION_LIMIT = 300` no primeiro commit.
- **Comentários de revisão que ficaram.** `# <-- NOVO IMPORT` e `# <-- NOVAS COLUNAS ABAIXO` no `eval.py` vieram em commits próprios. Parecem marcações para revisão que ficaram no código.
- **Zero TODOs.** Não há nenhum `TODO`, `FIXME` ou `HACK` no código. O único lembrete é o comentário `r=12, # adaptar para a rtx 5090` no LoRA.
