# Primeiros passos

## Pré-requisitos

- Python 3.10 ou superior.
- GPU NVIDIA com CUDA e suporte a BF16. `llm_ada/modelo/qwen_core.py` e `llm_ada/avaliacao/eval.py` param com erro se não encontrarem.
- O arquivo `dataset/dataset.xlsx`, com as colunas `question` e `answer` na primeira aba. Ele não vem no repositório (`.gitignore` ignora `dataset/*`).
- Para a avaliação: o Ollama rodando localmente, com o modelo do juiz baixado (`ollama pull atla/selene-mini`).
- Opcional: `HF_TOKEN` no ambiente, se o Hugging Face pedir. Os scripts não leem o `.env.example` sozinhos.

## Instalação

```bash
python3 -m venv .venv
source .venv/bin/activate
# instale torch e torchvision para a sua versão de CUDA (seletor do PyTorch)
python -m pip install -U -r requirements.txt
python -m pip install bert-score ollama          # a avaliação precisa, mas não estão no requirements.txt
python -m pip install -r requirements-hpo.txt    # só para o HPO
```

## Rodar

Rode tudo a partir da raiz do repositório.

```bash
python -m llm_ada.treino.train                            # treina e grava em saida/qwen35-4b-medpt
python -m llm_ada.avaliacao.eval --dry-run                 # confere a seleção sem carregar modelo
python -m llm_ada.avaliacao.eval                           # avalia o modelo padrão
python -m llm_ada.avaliacao.eval --modelo saida/outro-run  # avalia outro fine-tuning
python -m llm_ada.benchmark.benchmark saida/qwen35-4b-medpt/benchmarks --plots
python -m llm_ada.hpo.optuna --dry-run
python -m llm_ada.hpo.run_experiments --experiments 20
```

A avaliação recusa rodar se os arquivos de resultado já existirem. Mova `eval_*.jsonl` e `eval_comparisons.csv` antes de repetir.

## Testar

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q llm_ada
```

Nenhum teste precisa de GPU. Os de HPO são pulados se `optuna` e `mlflow` não estiverem instalados, e `tests/test_eval.py` precisa de `bert_score` e `ollama` instalados ou simulados. Hoje 1 teste falha de propósito conhecido; veja [Testes](../how-to-contribute/testing.md).

## Próximos passos

- [Arquitetura](architecture.md)
- [Avaliação](../systems/avaliacao.md)
- [Configuração](../reference/configuracao.md)
