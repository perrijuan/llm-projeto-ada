# Organização do repositório

A estrutura segue o padrão de pacote Python com código importável em `src/`,
mantendo artefatos de execução fora do versionamento. A raiz fica reservada para
metadados, documentação principal e configuração do pacote.

## Estrutura

```text
.
├── pyproject.toml                  # pacote, entry points e configuração setuptools
├── requirements/                   # dependências por finalidade
│   ├── base.txt
│   └── hpo.txt
├── src/ada_llm/                    # código importável do projeto
│   ├── data/                       # leitura, limpeza e preparação de datasets
│   ├── models/                     # carregamento Qwen, precisão e geração
│   ├── training/                   # treinos baseline e fine-tuning
│   ├── hpo/                        # buscas de hiperparâmetros
│   ├── evaluation/                 # métricas, benchmarks e avaliação
│   ├── tracking/                   # integração MLflow
│   ├── experiments/                # orquestração de experimentos
│   ├── ops/                        # rotinas operacionais/complementares
│   └── legacy/                     # compatibilidade de scripts antigos
├── scripts/                        # comandos operacionais de shell
├── comparativo_frameworks/         # comparativo Optuna × Hyperopt × Ray Tune
├── tests/                          # testes automatizados
├── docs/                           # documentação detalhada
├── dataset/                        # dados locais, não versionados
├── saida/                          # adapters/checkpoints locais, não versionados
└── resultados_mcs2/                # consolidação local de artefatos, não versionada
```

## Decisões aplicadas

1. **Pacote em `src/`**: evita importações acidentais a partir da raiz e deixa
   explícito quando o código está sendo executado como pacote instalado.
2. **Separação por responsabilidade**: dados, modelo, treino, HPO, avaliação,
   tracking e operação ficam em subpacotes independentes.
3. **Entry points declarativos**: `pyproject.toml` instala comandos como
   `ada-finetune-baseline` e `ada-hpo-frameworks`; módulos também podem ser
   executados com `python -m`.
4. **Artefatos fora do código**: `dataset/`, `saida/`, `mlruns/`, `logs/` e
   `resultados_mcs2/` continuam locais e ignorados pelo Git.
5. **Configuração explícita**: dependências ficam em `requirements/`; o pacote em
   `pyproject.toml` não prende versões pesadas de CUDA para não quebrar instalações
   específicas de GPU.
6. **Retomada operacional**: `scripts/rodar_mcs2.sh` usa os módulos instalados e
   preserva a sequência baseline → HPO. A consolidação continua em
   `scripts/consolidar_resultados_mcs2.sh`.

## Referências utilizadas

- [Python Packaging User Guide — src layout vs flat layout](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/):
  recomenda o layout `src/` para reduzir importações acidentais e aproximar o
  teste do ambiente instalado.
- [Real Python — Python Application Layouts](https://realpython.com/python-application-layouts/):
  separa código, testes, documentação e configuração em diretórios claros.
- [MLflow — Projects](https://mlflow.org/docs/latest/ml/projects/) e
  [MLflow — Tracking](https://mlflow.org/docs/latest/ml/tracking/):
  organizam experimentos por código versionado, ambiente reproduzível, parâmetros,
  métricas e artefatos.
- [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/):
  referência comum em engenharia de ML para separar dados, código, experimentos,
  relatórios e artefatos.

## Comandos equivalentes

```bash
python -m ada_llm.training.finetune_baseline --dataset dataset/multiclinsum2.xlsx --nome baseline-mcs2 --max-length 2048
python -m ada_llm.hpo.hpo_frameworks --dataset dataset/multiclinsum2.xlsx --nome cmp-mcs2 --max-length 2048
```

Depois de `pip install -e .`, também funcionam:

```bash
ada-finetune-baseline --dataset dataset/multiclinsum2.xlsx --nome baseline-mcs2 --max-length 2048
ada-hpo-frameworks --dataset dataset/multiclinsum2.xlsx --nome cmp-mcs2 --max-length 2048
```
