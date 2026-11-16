# Ferramentas

- **Sem build.** O projeto é Python puro, rodado com `python -m`. Não há `pyproject.toml` nem `setup.py`, então o pacote `llm_ada` não é instalável: funciona porque a raiz do repositório está no caminho de import.
- **Dependências:** `requirements.txt` (treino, avaliação, gráficos) e `requirements-hpo.txt` (optuna, mlflow, plotly, scikit-learn). Torch e torchvision são instalados à parte. Veja [Dependências](../reference/dependencias.md).
- **Sem lint ou formatação configurados.** Não há config de ruff, black, flake8 ou mypy.
- **Sem CI.** Não existe `.github/workflows`.
- **Verificação local:** `python3 -m unittest discover -s tests -v` e `python3 -m compileall -q llm_ada`.
- **Rastreamento:** MLflow com SQLite local em `saida/hpo/mlflow.db` (só no HPO).
- **Gráficos:** matplotlib com backend Agg, sem interface gráfica.
