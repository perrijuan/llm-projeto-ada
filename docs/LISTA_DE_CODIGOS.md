# Lista de códigos e comandos

Esta cópia foi atualizada a partir do projeto `llm_ada`. Os códigos de produção
mantêm as configurações atuais do projeto original. Apenas a documentação e
fixtures dos testes foram adaptadas para distribuição sem o dataset privado.

## Scripts principais

| Arquivo | Função |
| --- | --- |
| `src/ada_llm/training/train.py` | Treina QLoRA com Unsloth/SFTTrainer e mede as etapas automaticamente. |
| `src/ada_llm/training/finetune_baseline.py` | Baseline QLoRA com hiperparâmetros padrão do `src/ada_llm/training/train.py`, `--dataset` e `--nome` (grava em `saida/<nome>/`). |
| `src/ada_llm/hpo/hpo_frameworks.py` | Compara Random, TPE, GP e HEBO no mesmo orçamento: poda por `eval_loss`, maximiza ROUGE-L, avalia o melhor no teste separado e registra tudo no MLflow (`saida/<nome>/`). |
| `src/ada_llm/evaluation/metricas_texto.py` | ROUGE-1/2/L, Token-F1 e Exact Match sem dependências, com acentos preservados. |
| `src/ada_llm/data/prepare_multiclinsum.py` | Converte o zip do MultiClinSum2 (pares .txt ou JSON/CSV) para o `.xlsx` com `question` e `answer`; não baixa nada. |
| `src/ada_llm/evaluation/eval.py` | Gera respostas do modelo base e do adaptador treinado, com benchmark. |
| `src/ada_llm/evaluation/benchmark.py` | Coleta tempos via contextos e gera relatórios dos JSONs existentes. |
| `src/ada_llm/evaluation/benchmark_plots.py` | Gera os gráficos PNG dos benchmarks sem interface gráfica. |
| `src/ada_llm/hpo/optuna.py` | Executa a busca de hiperparâmetros e seleciona a menor loss final. É a entrada direta recomendada para seu fluxo. |
| `src/ada_llm/tracking/mlflow_tracking.py` | Configura MLflow e registra metadados, resultados e adaptadores dos trials. |
| `src/ada_llm/models/qwen_core.py` | Carrega o modelo e o LoRA e gera respostas. |
| `src/ada_llm/data/data_clean.py` | Lê o Excel, divide os dados e aplica o chat template. |
| `src/ada_llm/legacy/unslooth.py` | Entrada alternativa que chama o mesmo treino de `src/ada_llm/training/train.py`. |
| `src/ada_llm/experiments/run_experiments.py` | Alternativa opcional com limite total acumulado de trials; não é necessária para executar `src/ada_llm/hpo/optuna.py`. |

## Sequência para fazer o benchmark

Configure o ambiente conforme `GITHUB.md` e `README.md`, instale PyTorch/CUDA
compatível com sua GPU e as dependências e coloque o dataset em
`dataset/dataset.xlsx`. A primeira aba deve conter `question` e `answer`.
O pacote não inclui o dataset nem modelos treinados.

Execute os comandos abaixo dentro da pasta do projeto. Use o Python do ambiente
virtual que você preparou para essa cópia.

```bash
# 1. Treinar: registra tempos reais automaticamente.
.venv/bin/python -m ada_llm.training.train

# 2. Conferir quais perguntas serão usadas, sem inferência.
.venv/bin/python -m ada_llm.evaluation.eval --dry-run

# 3. Gerar as respostas e medir as duas rodadas.
.venv/bin/python -m ada_llm.evaluation.eval

# 4. Reunir os benchmarks já produzidos em relatório e gráficos.
.venv/bin/python -m ada_llm.evaluation.benchmark saida/qwen35-4b-medpt/benchmarks --plots

# Alternativa: regenerar apenas os gráficos.
.venv/bin/python -m ada_llm.evaluation.benchmark_plots saida/qwen35-4b-medpt/benchmarks
```

Cada execução medida cria uma pasta exclusiva em
`saida/qwen35-4b-medpt/benchmarks/`, com JSON, `report.txt` e `assets/*.png`.
O comando `src/ada_llm/evaluation/benchmark.py` acima processa resultados existentes: ele não inicia
treino ou inferência. O `src/ada_llm/evaluation/eval.py` preserva a proteção contra sobrescrita de suas
respostas; mova os resultados anteriores se precisar repetir a geração.

Os passos de treino medidos são microbatches, com forward/backward juntos.
Fases aninhadas se sobrepõem, portanto não some seus tempos. RSS mede RAM do
processo; não é VRAM. A sincronização CUDA nas fronteiras permite atribuir tempo
aos kernels e pode acrescentar custo ao processo.

## Depois do benchmark: executar Optuna diretamente

```bash
# Mostrar o plano (requer o dataset local para calcular a assinatura).
.venv/bin/python -m ada_llm.hpo.optuna --n-trials 20 --study-name qwen-mlflow-v2 --dry-run

# Executar 20 novos trials, registrar no MLflow e selecionar o melhor.
.venv/bin/python -m ada_llm.hpo.optuna --n-trials 20 --study-name qwen-mlflow-v2
```

`--n-trials 20` adiciona 20 tentativas a cada chamada. O melhor trial concluído é
selecionado pela menor `final_eval_loss`; os parâmetros e caminho do adaptador
ficam em `saida/hpo/qwen-mlflow-v2/best_params.json`. O fluxo direto não precisa
de `src/ada_llm/experiments/run_experiments.py` nem produz o `best_trial.json` específico desse wrapper.
Mudanças em dados, código, seed ou espaço de busca exigem outro nome de estudo.

O fluxo do Optuna registra tempo global e pico de VRAM no MLflow. As medições
detalhadas por fase de `src/ada_llm/evaluation/benchmark.py` estão integradas às entradas `src/ada_llm/training/train.py` e
`src/ada_llm/evaluation/eval.py`, não ao worker de cada trial do Optuna.

Para abrir a interface MLflow em outro terminal:

```bash
.venv/bin/mlflow ui --backend-store-uri "sqlite:///$(pwd)/saida/hpo/mlflow.db" --host 127.0.0.1 --port 5000
```

Abra http://127.0.0.1:5000 e selecione `ada-qlora-optuna`.

## Testes incluídos

| Arquivo | Verificação |
| --- | --- |
| `tests/test_data_clean.py` | Preparação dos dados e templates. |
| `tests/test_eval.py` | Seleção e persistência das duas rodadas de respostas. |
| `tests/test_benchmark.py` | Contagem e tempos, falhas, relatórios e gráficos. |
| `tests/test_optuna_training.py` | Optuna/MLflow com worker de treino simulado. |
| `tests/test_experiments.py` | Limite acumulado, retomada e seleção do melhor trial. |
| `tests/test_mlflow_tracking.py` | Runs pai/filho e registros MLflow em processo separado. |

```bash
.venv/bin/python -m unittest discover -s tests -v
```

As dependências de `requirements/base.txt` e `requirements/hpo.txt` são necessárias
para executar todos os testes. Os testes não treinam o modelo nem usam o dataset
privado; os testes de orquestração usam uma assinatura sintética de dados.

## Documentação e configuração

- `../README.md`: instalação e fluxo do projeto.
- `GITHUB.md`: uso desta cópia para Git.
- `HPO.md`: espaço de busca, parâmetros e interpretação dos trials.
- `MLFLOW_GUIDE.md`: funcionamento e simplificação do MLflow.
- `RUN_EXPERIMENTS.md`: wrapper opcional de limite total.
- `requirements/base.txt` e `requirements/hpo.txt`: dependências.
- `.env.example`: modelo sem credenciais para configuração local opcional.
- `.gitignore`: exclusão de ambientes, dados, pesos, resultados e credenciais.
- `dataset/README.md`: formato esperado do dataset local.

O ZIP inclui os arquivos acima e esta lista. Não inclui `.git`, `.env`, ambiente
virtual, caches, planilhas privadas, pesos, resultados, logs ou bancos SQLite.
