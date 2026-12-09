# Cópia para GitHub

Esta pasta contém uma cópia do código e da documentação. O ambiente virtual,
dataset original, adaptadores, checkpoints, resultados, logs e bancos de estudos
não foram copiados. O projeto original e seus processos não foram alterados.

## Configuração local

Crie um ambiente nesta cópia e instale PyTorch compatível com sua GPU/CUDA antes
das demais dependências, como descrito no README. Depois:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements/base.txt
# Opcional: busca de hiperparâmetros
pip install -r requirements/hpo.txt
```

O `.env` local contém somente campos vazios/padrões e é ignorado pelo Git.
O arquivo `.env.example` é o modelo que pode ser publicado. Ao clonar o repositório:

```bash
cp .env.example .env
```

Preencha `HF_TOKEN` somente se precisar autenticar no Hugging Face. Os scripts
não carregam `.env` automaticamente. Para disponibilizar as variáveis no Bash:

```bash
set -a
source .env
set +a
```

As configurações de treino continuam em `train.py`; opções de busca continuam
nos argumentos de `optuna.py`. O `.env` não substitui essas configurações.
Coloque seu dataset em `dataset/dataset.xlsx` antes de treinar ou usar `--dry-run`.
Nenhum modelo ou estudo treinado está incluído nesta cópia.

## Publicação

Na pasta desta cópia:

```bash
git init
git add .
git status
```

O `.env`, o ambiente virtual e os dados/resultados locais ficam fora do Git.
Crie o repositório no GitHub e configure o remoto antes de fazer commit/push.
Esta preparação não publica nada automaticamente.
