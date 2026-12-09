# Comparativo Optuna × Hyperopt × Ray Tune — MultiClinSum2

Este pacote roda um HPO comparativo separado do treinamento atual. Ele:

- baixa `multiclinsum2_test_set_with_summaries.zip` do Zenodo automaticamente;
- converte para `dados_multiclinsum2/multiclinsum2.xlsx`;
- compara `unsloth/Qwen3.5-9B` e `unsloth/Qwen3.5-4B`;
- executa Optuna, Hyperopt e Ray Tune sequencialmente, um trial por vez;
- usa exatamente 3 épocas de treino em todos os trials/frameworks;
- busca apenas `learning_rate` e `warmup_ratio`;
- usa ROUGE-L de validação como objetivo;
- registra ROUGE-1/2/L, Token-F1, Exact Match, TTFT, TTLT/tempo total, TPOT e tokens/s no MLflow;
- grava tudo em `saida/<nome>/` dentro desta pasta.

Observação de comparação: Optuna e Hyperopt usam TPE; Ray Tune usa o gerador padrão de busca aleatória (`BasicVariantGenerator`). Todos usam o mesmo espaço de busca, split, 3 épocas fixas, orçamento de trials, seed base e métricas. O script é autônomo e não depende do pacote `ada_llm` nem de instalação editável do repositório.

## Estrutura

```text
comparativo_frameworks/
├── README.md
├── codigo/
│   └── hpo_comparativo.py
├── dependencias/
│   └── requirements.txt
├── scripts/
│   └── rodar_comparativo.sh
├── dados_multiclinsum2/   # criado em runtime; zip + xlsx
└── saida/                 # criado em runtime; MLflow, adapters, CSV e plots
```


## Comandos completos no Windows PowerShell

Ajuste apenas o `cd` para a pasta onde está o repositório/ZIP da branch `teste-hyperparametros-perri`:

```powershell
# 1) Entrar na pasta e ativar o ambiente
cd "C:\Users\Professor\Desktop\perri\teste 9-12-26\llm-projeto-ada-teste-hyperparametros-perri"
conda activate perri_dl

# 2) Atualizar a branch (somente se for clone git; se for ZIP, baixe a branch de novo)
git pull origin teste-hyperparametros-perri

# 3) Instalar/atualizar dependências (não precisa pip install -e .)
# Não use `-U torch` sem versão: torch 2.15+ ainda não é aceito pelo Unsloth e o pip pode trocar o build CUDA por CPU.
python -m pip install -U pip
python -m pip install torch==2.14.1+cu130 torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -U mslk --index-url https://download.pytorch.org/whl/cu130
python -m pip install -U -r comparativo_frameworks\dependencias\requirements.txt

# 4) Baixar os modelos para o cache do Hugging Face (uma vez, com internet)
python -c "from huggingface_hub import snapshot_download as d; [d(m) for m in ['unsloth/Qwen3.5-9B','unsloth/Qwen3.5-4B']]"

# 5) Baixar/converter o MultiClinSum2 em comparativo_frameworks\dados_multiclinsum2 (uma vez)
python comparativo_frameworks\codigo\hpo_comparativo.py --online --dry-run

# 6) Encerrar restos de execuções antigas do Ray
ray stop --force

# 7) Teste real curto: 1 trial por framework por modelo (6 trials no total)
python comparativo_frameworks\codigo\hpo_comparativo.py --nome cmp-frameworks-mcs2-e3 --max-length 2048 --online --n-trials 1

# 8) Execução completa: 12 trials por framework por modelo (72 trials no total)
python comparativo_frameworks\codigo\hpo_comparativo.py --nome cmp-frameworks-mcs2-e3 --max-length 2048 --online

# 9) Abrir o MLflow em outro PowerShell, com o mesmo ambiente ativo
conda activate perri_dl
cd "C:\Users\Professor\Desktop\perri\teste 9-12-26\llm-projeto-ada-teste-hyperparametros-perri"
mlflow ui --backend-store-uri sqlite:///comparativo_frameworks/saida/cmp-frameworks-mcs2-e3/mlflow.db --port 5001
```

Depois que modelos e dataset já estiverem no cache, `--online` pode ser removido. Para retomar uma execução interrompida, repita exatamente o mesmo comando do passo 7 ou 8 com o mesmo `--nome`.

## 1. Preparar ambiente na RTX 5080

Na raiz do repositório:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip

# RTX 5080 é Blackwell; use build CUDA recente compatível com o driver.
# A versão precisa ficar abaixo de torch 2.15 enquanto o Unsloth exigir torch<2.15.
python -m pip install torch==2.14.1+cu130 torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -U mslk --index-url https://download.pytorch.org/whl/cu130
python -m pip install -U -r comparativo_frameworks/dependencias/requirements.txt
```

Se o projeto já tiver `.venv`, basta instalar `comparativo_frameworks/dependencias/requirements.txt` dentro dele.

## 2. Teste rápido sem GPU/treino

Este smoke test cria resultados sintéticos e valida Optuna, Hyperopt, Ray Tune, MLflow, tqdm e geração dos CSV/plots:

```bash
cd comparativo_frameworks
HPO_COMPARATIVO_FAKE_WORKER=1 ./scripts/rodar_comparativo.sh \
  --dataset ../dataset/multiclinsum2.xlsx \
  --nome smoke-frameworks --n-trials 1 --skip-test
```

Se `../dataset/multiclinsum2.xlsx` não existir, omita `--dataset` e o script baixará/converterá o dataset em `dados_multiclinsum2/`.

## 3. Execução real

Linux/macOS/Git Bash:

```bash
cd comparativo_frameworks
./scripts/rodar_comparativo.sh --nome cmp-frameworks-mcs2-e3 --max-length 2048
```

Windows PowerShell (na raiz do repositório, com o env ativo):

```powershell
python comparativo_frameworks/codigo/hpo_comparativo.py --nome cmp-frameworks-mcs2-e3 --max-length 2048
```

O padrão é 12 trials por framework por modelo: 3 frameworks × 2 modelos × 12 = 72 trials. Mesmo na RTX 5080 isso pode levar dias. Para uma primeira execução menor:

```bash
./scripts/rodar_comparativo.sh --nome cmp-frameworks-mcs2-e3 --max-length 2048 --n-trials 4
```

No Windows PowerShell, o equivalente é:

```powershell
python comparativo_frameworks/codigo/hpo_comparativo.py --nome cmp-frameworks-mcs2-e3 --max-length 2048 --n-trials 4
```

Importante: como a configuração agora fixa 3 épocas, não reutilize uma pasta/`--nome` de execução antiga com épocas variáveis; o script bloqueia essa mistura. Use `cmp-frameworks-mcs2-e3` ou outro nome novo.

Para retomar após interrupção, repita exatamente o mesmo comando e o mesmo `--nome`. O Optuna usa SQLite, o Hyperopt salva `hyperopt_trials.pkl`, o Ray Tune salva `ray_results/`, e os trials de treino retomam checkpoints do Trainer.

### 3.1 Sem internet (padrão)

O comparativo roda **offline por padrão**: usa somente modelos já presentes no cache do Hugging Face e dataset local. Na primeira preparação com internet, rode os downloads uma vez com `--online` ou baixe os modelos manualmente.

Com internet, uma vez:

```powershell
# pacotes, se precisar preparar outra máquina sem internet
python -m pip download -r comparativo_frameworks/dependencias/requirements.txt -d C:\wheels
# modelos no cache do Hugging Face (%USERPROFILE%\.cache\huggingface)
python -c "from huggingface_hub import snapshot_download as d; [d(m) for m in ['unsloth/Qwen3.5-9B','unsloth/Qwen3.5-4B']]"
# dataset em comparativo_frameworks/dados_multiclinsum2
python comparativo_frameworks/codigo/hpo_comparativo.py --online --dry-run
```

Sem internet:

```powershell
ray stop --force
python comparativo_frameworks/codigo/hpo_comparativo.py --nome cmp-frameworks-mcs2-e3 --max-length 2048
```

O modo offline liga `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `HF_DATASETS_OFFLINE`, desliga a telemetria do Ray/Hugging Face e repassa essas variáveis aos trials. Se o dataset não estiver na pasta, o script para com uma mensagem em vez de tentar baixar.

### 3.2 Windows (PowerShell) passo a passo

Tudo na raiz do repositório, no Anaconda PowerShell Prompt (ou PowerShell com conda).

**1. Ativar o env e instalar dependências (uma vez por pasta nova ou ZIP novo)**

```powershell
conda activate perri_dl
cd "C:\caminho\llm-projeto-ada-teste-hyperparametros-perri"
python -m pip install torch==2.14.1+cu130 torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -U mslk --index-url https://download.pytorch.org/whl/cu130
python -m pip install -U -r comparativo_frameworks/dependencias/requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

O último comando precisa mostrar `2.14.1+cu130` e `True`. Se mostrar `+cpu` ou `False`, o PyTorch CUDA foi substituído; refaça a primeira linha do torch com `--force-reinstall`.

Não é necessário `pip install -e .`; o comparativo é autônomo e não importa `ada_llm`.

**2. Preparar modelos e dataset (uma vez, com internet)**

```powershell
python -c "from huggingface_hub import snapshot_download as d; [d(m) for m in ['unsloth/Qwen3.5-9B','unsloth/Qwen3.5-4B']]"
python comparativo_frameworks/codigo/hpo_comparativo.py --online --dry-run
```

**3. Rodar (offline, padrão)**

```powershell
ray stop --force
python comparativo_frameworks/codigo/hpo_comparativo.py --nome cmp-frameworks-mcs2-e3 --max-length 2048
```

Teste curto: acrescente `--n-trials 1`. Só um framework: `--frameworks ray` (ou `optuna`, `hyperopt`). Escolher GPU: `--gpu 0`.

**4. Retomar após queda:** repita o mesmo comando com o mesmo `--nome`.

**5. Ver no MLflow**

```powershell
mlflow ui --backend-store-uri sqlite:///comparativo_frameworks/saida/cmp-frameworks-mcs2-e3/mlflow.db --port 5001
```

Abra http://127.0.0.1:5001.

**Opções novas**

| Opção | O que faz |
|---|---|
| (nenhuma) | Offline: usa só modelos do cache do Hugging Face e dataset local; desliga estatísticas do Unsloth e telemetria do Ray/HF. |
| `--online` | Permite baixar modelos e dataset. |
| `--offline` | Igual ao padrão (explícito). |

**Erros comuns**

| Erro | Solução |
|---|---|
| `No module named 'ada_llm'` | Você está rodando uma cópia antiga; baixe/atualize esta branch. O script atual não importa `ada_llm`. |
| Modelo não encontrado / `LocalEntryNotFoundError` | Modelo fora do cache: rode o passo 2 com internet ou execute o treino uma vez com `--online`. |
| `Modo offline: coloque ... multiclinsum2.xlsx` | Dataset ausente: rode `--online --dry-run` com internet ou passe `--dataset C:\...\multiclinsum2.xlsx`. |
| `Este treino requer uma GPU NVIDIA com CUDA` ou `torch.cuda.is_available()` retorna `False` | O pip instalou PyTorch `+cpu`. Reinstale `torch==2.14.1+cu130 torchvision==0.29.1+cu130` pelo índice `cu130`, sem usar `-U torch` sem versão. |
| `c10.dll` / `WinError 1114` ao importar torch | Instale o Visual C++ Redistributable x64 atualizado (`https://aka.ms/vc14/vc_redist.x64.exe`) e abra outro PowerShell. |
| Terminal parece parado após `trial 0000` | O treino roda em subprocesso. Abra o `worker.log` indicado no terminal; ele agora é gravado sem buffer. Também confira `nvidia-smi` para ver uso da GPU. |

## 4. Acompanhar

O terminal mostra barras `tqdm` com modelo e framework, por exemplo `Qwen3.5-9B optuna`, além do progresso interno do Trainer. Para abrir o MLflow:

```bash
cd comparativo_frameworks
../.venv/bin/mlflow ui --backend-store-uri sqlite:///saida/cmp-frameworks-mcs2-e3/mlflow.db --port 5001
```

Arquivos principais:

- `saida/<nome>/comparacao_frameworks.csv/json/png` — comparação final de HPO;
- `saida/<nome>/tokens_por_segundo.png` — tokens/s médio no teste por modelo/framework;
- `saida/<nome>/<modelo>/<framework>/trials.csv` — métricas de cada trial;
- `saida/<nome>/<modelo>/<framework>/trial_*/adapter/` — adapters LoRA;
- `saida/<nome>/mlflow.db` e `mlartifacts/` — rastreamento MLflow.

## 5. Métricas de latência

Cada resposta gerada registra:

- `ttft_seconds`: tempo até o primeiro token, incluindo prefill;
- `ttlt_seconds` / `total_latency_seconds`: tempo total de geração;
- `tpot_seconds`: tempo médio por token depois do primeiro;
- `tokens_per_second`: tokens gerados por segundo;
- `output_tokens`: número de tokens gerados.

Os agregados aparecem como média, P50 e P95 em validação/teste. Para comparar 9B × 4B, use principalmente `test_gen_tokens_per_second_mean`, `test_gen_ttft_seconds_p50` e `test_gen_ttlt_seconds_p50` no MLflow ou em `trials.csv`/`comparacao_frameworks.csv`.
