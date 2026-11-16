# Fluxo de desenvolvimento

1. **Branch.** Crie um branch a partir do `main`. O clone local está hoje no branch `eval-duas-etapas`, com a reorganização em pastas ainda sem commit.
2. **Código.** Siga [Padrões e convenções](patterns-and-conventions.md), principalmente a ordem de imports do Unsloth e os imports preguiçosos.
3. **Teste sem GPU.** Rode a suíte e o `--dry-run` do que você mudou:
   ```bash
   python3 -m unittest discover -s tests -v
   python -m llm_ada.avaliacao.eval --dry-run
   python -m llm_ada.hpo.optuna --dry-run
   ```
4. **Teste na GPU.** Mudanças em `qwen_core.py`, `train.py` ou na geração do `eval.py` só são validadas de verdade numa máquina com CUDA e BF16. Para uma volta rápida, use uma planilha pequena e reduza `EVAL_QUESTION_LIMIT`.
5. **Docs.** Atualize o `README.md` e os arquivos de `docs/`.
6. **PR.** Abra o PR no GitHub ([perrijuan/llm-projeto-ada](https://github.com/perrijuan/llm-projeto-ada)).

Atenção ao HPO: qualquer mudança em `train.py`, `data_clean.py`, `qwen_core.py`, `mlflow_tracking.py` ou `optuna.py` muda a assinatura do estudo. Estudos antigos não serão retomados.
