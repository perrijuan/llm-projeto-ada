# LLM Projeto ADA

Fine-tuning QLoRA com Unsloth para sumarização clínica em português, com avaliação,
benchmarks, MLflow e comparação de frameworks de otimização de hiperparâmetros.

O repositório usa o MultiClinSum2 e modelos Qwen 3.5 em 4 bits. A precisão de
treino/inferência é escolhida automaticamente: BF16 em GPUs compatíveis e FP16 em
GPUs mais antigas.

## Estrutura

```text
├── pyproject.toml              # pacote Python e entry points
├── requirements/               # dependências base e de HPO
├── src/ada_llm/                # código importável
│   ├── data/                   # limpeza e preparação de datasets
│   ├── models/                 # Qwen, precisão e geração
│   ├── training/               # baseline e fine-tuning
│   ├── hpo/                    # Optuna e comparativo de samplers
│   ├── evaluation/             # métricas e benchmarks
│   ├── tracking/               # MLflow
│   ├── experiments/            # orquestração de experimentos
│   └── ops/                    # operações e complementação de artefatos
├── scripts/                    # execução e consolidação operacional
├── comparativo_frameworks/     # Optuna × Hyperopt × Ray Tune
├── tests/
├── docs/
├── dataset/                    # dados locais, ignorados pelo Git
└── saida/                      # adapters/checkpoints locais, ignorados pelo Git
```

A justificativa e as referências de engenharia de ML estão em
[docs/ORGANIZACAO.md](docs/ORGANIZACAO.md).

## Instalação

Use Python 3.10+ e instale primeiro o PyTorch adequado à sua GPU pelo
[seletor oficial](https://pytorch.org/get-started/locally/). Enquanto o Unsloth
exigir `torch<2.15`, não instale o torch 2.15+: em CUDA 13 use, por exemplo,
`python -m pip install torch==2.14.1+cu130 torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130`.
Depois:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U -r requirements/base.txt
python -m pip install -U -r requirements/hpo.txt
python -m pip install -e . --no-deps
```

Configure `HF_TOKEN` no ambiente quando necessário; nunca salve tokens no código.

## MultiClinSum2

Preparar o zip para Excel:

```bash
python -m ada_llm.data.prepare_multiclinsum \
  dataset/multiclinsum2_test_set_with_summaries.zip \
  dataset/multiclinsum2.xlsx
```

Baseline:

```bash
python -m ada_llm.training.finetune_baseline \
  --dataset dataset/multiclinsum2.xlsx \
  --nome baseline-mcs2 \
  --max-length 2048
```

HPO comparando Random, TPE, Gaussian Process e HEBO no Optuna:

```bash
python -m ada_llm.hpo.hpo_frameworks \
  --dataset dataset/multiclinsum2.xlsx \
  --nome cmp-mcs2 \
  --max-length 2048
```

Execução encadeada baseline → HPO:

```bash
./scripts/rodar_mcs2.sh
```

Como o pacote é instalado em modo editável, os comandos abaixo também ficam
disponíveis:

```bash
ada-finetune-baseline --dataset dataset/multiclinsum2.xlsx --nome baseline-mcs2 --max-length 2048
ada-hpo-frameworks --dataset dataset/multiclinsum2.xlsx --nome cmp-mcs2 --max-length 2048
```

## Comparativo Optuna × Hyperopt × Ray Tune

O pacote em `comparativo_frameworks/` baixa/prepara o MultiClinSum2 em pasta
separada, compara os três frameworks nos modelos 9B e 4B e registra ROUGE-1/2/L,
Token-F1, Exact Match, TTFT, TTLT, TPOT e tokens/s no MLflow.

```bash
cd comparativo_frameworks
./scripts/rodar_comparativo.sh --nome cmp-frameworks-mcs2-e3 --max-length 2048
```

### Windows PowerShell

No Windows, não use o script `.sh`: rode o Python diretamente na raiz do repositório.
Exemplo mínimo depois de ativar o ambiente e instalar as dependências:

```powershell
conda activate perri_dl
cd "C:\caminho\para\llm-projeto-ada-teste-hyperparametros-perri"
ray stop --force
python comparativo_frameworks\codigo\hpo_comparativo.py --nome cmp-frameworks-mcs2-e3 --max-length 2048 --online --n-trials 1
```

A sequência completa — instalação, download dos modelos/dataset, teste curto,
execução completa e MLflow — está em
[comparativo_frameworks/README.md](comparativo_frameworks/README.md#comandos-completos-no-windows-powershell).

## MLflow e artefatos

Os treinos registram parâmetros, métricas, adaptadores, gráficos, respostas,
logs e metadados no MLflow. A consolidação local dos artefatos MultiClinSum2 fica
em `resultados_mcs2/`:

```bash
./scripts/consolidar_resultados_mcs2.sh --once
```

`dataset/`, `saida/`, `logs/`, `mlruns/` e `resultados_mcs2/` são artefatos locais
e não devem ser versionados.

## Verificação

```bash
python -m compileall -q src tests comparativo_frameworks/codigo
python -m unittest discover -s tests -v
python -m ada_llm.training.finetune_baseline --dataset dataset/multiclinsum2.xlsx --nome dry --dry-run
python -m ada_llm.hpo.hpo_frameworks --dataset dataset/multiclinsum2.xlsx --nome dry --dry-run
```

## Documentação

- [Organização e referências](docs/ORGANIZACAO.md)
- [Guia de HPO](docs/HPO.md)
- [Guia de MLflow](docs/MLFLOW_GUIDE.md)
- [Execução de experimentos](docs/RUN_EXPERIMENTS.md)
- [Lista de códigos](docs/LISTA_DE_CODIGOS.md)
- [Notas de GitHub/instalação](docs/GITHUB.md)

Este projeto é educacional e não valida modelos para uso clínico.
