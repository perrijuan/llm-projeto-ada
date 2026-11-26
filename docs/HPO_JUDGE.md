# Optuna guiado pelo LLM as a Judge

`llm_ada/hpo/optuna_judge.py` faz a mesma busca de hiperparâmetros QLoRA do
[HPO.md](HPO.md), mas o **objetivo do Optuna passa a ser a nota média do
LLM as a Judge** (Selene via Ollama, o mesmo prompt usado em `eval.py`), e não a
`eval_loss`. A `eval_loss` continua sendo calculada e registrada, só não guia a busca.

O estudo por loss (`llm_ada/hpo/optuna.py`) continua existindo e funcionando.

## Por que é possível

O Optuna não sabe de onde vem a métrica: ele recebe um número e sugere os
próximos hiperparâmetros. Usamos a **interface ask-and-tell**
([documentação](https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/009_ask_and_tell.html)):

```python
trial = study.ask()                 # Optuna sugere os hiperparâmetros
nota = objective.evaluate(trial)    # treino -> respostas -> juiz
study.tell(trial, nota)             # devolve a nota ao Optuna
```

Ela separa "sugerir" de "avaliar". Isso permite fechar um trial depois
(`--finish-pending`) e marcar como `FAIL` quando o juiz falha, sem inventar nota.

## Arquitetura

```
                     ┌──────────────────────────┐
                     │ JudgeStudySettings       │  configuração + assinatura do estudo
                     └────────────┬─────────────┘
                                  │
 ┌────────────────────────────────▼──────────────────────────────────┐
 │ JudgeStudy           ask() ──► JudgeObjective.evaluate(trial) ──► tell()
 │   run / finish_pending / export                                   │
 └────────────────────────────────┬──────────────────────────────────┘
                                  │ compõe
        ┌─────────────────────────┼──────────────────────────┐
        ▼                         ▼                          ▼
 ┌──────────────┐        ┌────────────────┐        ┌────────────────────┐
 │ TrainingStep │        │ GenerationStep │        │ JudgeScorer        │
 │ subprocesso  │        │ subprocesso    │        │ usa LLMJudge       │
 │ treina QLoRA │        │ gera respostas │        │ (avaliacao/        │
 │ result.json  │        │ predictions.   │        │  llm_judge.py)     │
 └──────────────┘        │ jsonl          │        │ devolve JudgeResult│
        ▲                └────────────────┘        └────────────────────┘
        └── ambos herdam de SubprocessStep
```

| Classe | Responsabilidade |
| --- | --- |
| `JudgeStudySettings` | Dataclass imutável com os parâmetros do estudo, caminhos e a assinatura (`study_config.json`). |
| `SubprocessStep` | Base que roda `python -m módulo --flag trial_config.json` e grava o log. |
| `TrainingStep` | Treina o QLoRA com o worker já existente de `optuna.py`; lê a `eval_loss`. |
| `GenerationStep` | Carrega o adapter em 4 bits (como o `eval.py`) e gera as respostas. |
| `LLMJudge` | O juiz (prompt de 0 a 10), agora em `avaliacao/llm_judge.py`, usado pelo `eval.py` e pelo HPO. |
| `JudgeScorer` | Aplica o `LLMJudge` a todas as respostas do trial e libera a VRAM do Ollama. |
| `JudgeResult` | Média, desvio, mínimo, quantidade e zeros; `mean` é o valor dado ao Optuna. |
| `JudgeObjective` | Liga os três passos para um trial e registra tudo no MLflow. |
| `JudgeStudy` | Cria/retoma o estudo (`direction="maximize"`) e conduz o ciclo ask-and-tell. |

Treino e geração rodam em **subprocessos**: quando terminam, a VRAM é liberada.
O juiz roda depois e é descarregado do Ollama (`keep_alive=0`) antes do próximo
treino. Assim, só um modelo ocupa a GPU por vez.

## Partes principais do código

### 1. O juiz compartilhado (`llm_ada/avaliacao/llm_judge.py`)

A classe `LLMJudge` saiu do `eval.py` sem mudar o prompt. `eval.py` agora faz
`from llm_ada.avaliacao.llm_judge import LLMJudge, MODELO_JUIZ` e continua
chamando `avaliar_pergunta()`, com o mesmo comportamento de antes.

Para o Optuna foi adicionado `nota()`, que é **estrito**:

```python
def nota(self, row, tentativas=3):
    """Versão estrita para o Optuna: resposta vazia vale 0; falha do juiz é erro."""
    if not (row.get('prediction') or '').strip():
        return {'llm_score': 0, 'llm_justificativa': 'Resposta vazia.'}
    ultimo_erro = None
    for _ in range(tentativas):
        try:
            return self._julgar(row)
        except Exception as error:
            ultimo_erro = error
    raise JudgeError(f"Juiz falhou após {tentativas} tentativas: {ultimo_erro}")
```

No `eval.py`, um erro do Ollama vira nota 0. No HPO isso seria perigoso: o TPE
acharia que os hiperparâmetros são ruins. Por isso, no estudo, a falha vira
`JudgeError`, e o trial é marcado como `FAIL`.

O juiz roda com `options={"temperature": 0, "seed": 42}`, para que a mesma
resposta receba a mesma nota.

### 2. Do conjunto de notas ao número do Optuna (`JudgeScorer` + `JudgeResult`)

```python
class JudgeScorer:
    def score(self, trial_dir: Path) -> JudgeResult:
        rows = [...]                          # predictions.jsonl do trial
        scores = []
        try:
            for row in rows:
                verdict = self.judge.nota(row)
                scores.append(verdict["llm_score"])
                ...                           # grava judgments.jsonl
        finally:
            self.judge.descarregar()          # libera a VRAM para o próximo treino
        return JudgeResult.from_scores(scores)
```

### 3. Um trial (`JudgeObjective.evaluate`)

```python
def evaluate(self, trial) -> float:
    params = base.suggest_params(trial, ...)          # mesmo espaço de busca do HPO.md
    ...
    self.trainer.run(config_path)                     # 1. treina
    trial.set_user_attr("final_eval_loss", self.trainer.eval_loss(trial_dir))

    self.generator.run(config_path)                   # 2. gera respostas
    trial.set_user_attr("predictions_ready", True)

    result = self.scorer.score(trial_dir)             # 3. juiz
    self.scorer.log_to_mlflow(self.mlflow, trial_dir, result)
    return result.mean                                # valor otimizado
```

### 4. O estudo (`JudgeStudy.run`)

```python
def run(self, n_trials: int) -> None:
    for _ in range(n_trials):
        trial = self.study.ask()
        try:
            value = self.objective.evaluate(trial)
        except (base.TrialExecutionError, JudgeError) as error:
            self.study.tell(trial, state=TrialState.FAIL)
            continue
        self.study.tell(trial, value)
```

### 5. Montagem (`main`)

O `main` só cria os objetos e liga um ao outro, sem regra de negócio:

```python
objective = JudgeObjective(
    settings, tracking_uri, mlflow,
    trainer=TrainingStep(), generator=GenerationStep(),
    scorer=JudgeScorer(LLMJudge(settings.judge_model, options=OPCOES_DETERMINISTICAS)),
)
study = JudgeStudy(settings, optuna, objective)
study.finish_pending()
study.run(settings.n_trials)
study.export(mlflow)
```

Como as dependências entram pelo construtor, os testes trocam o Ollama e os
subprocessos por versões falsas (`tests/test_optuna_judge.py`) sem GPU.

## Como executar

Pré-requisitos: o ambiente do projeto, `requirements-hpo.txt` e o Ollama rodando
com o modelo do juiz (`ollama pull atla/selene-mini`).

```bash
python -m llm_ada.hpo.optuna_judge --dry-run                   # mostra o plano
python -m llm_ada.hpo.optuna_judge --n-trials 12               # estudo completo
python -m llm_ada.hpo.optuna_judge --judge-questions 20        # mais rápido, mais ruidoso
python -m llm_ada.hpo.optuna_judge --finish-pending            # só julga trials interrompidos
python -m llm_ada.hpo.optuna_judge --study-name qwen-judge-ext --extended
```

| Opção | Padrão | Efeito |
| --- | --- | --- |
| `--judge-questions` | 40 | Perguntas julgadas por trial |
| `--judge-model` | `atla/selene-mini` | Modelo do juiz no Ollama |
| `--study-name` | `qwen35-4b-judge` | Estudo separado do estudo por loss |
| `--experiment-name` | `ada-qlora-optuna-judge` | Experimento no MLflow |

## Saídas

Em `saida/hpo/<study-name>/`:

- `trial_XXXX/predictions.jsonl`: respostas do modelo treinado
- `trial_XXXX/judgments.jsonl`: nota e justificativa do juiz por pergunta
- `trial_XXXX/judge_result.json`: `llm_judge_mean`, `std`, `minimum`, `n`, `zeros`
- `trials.csv`: uma linha por trial, com `llm_judge_mean`, `final_eval_loss` e os parâmetros
- `best_params.json`, gráficos `*.html` e `param_importances.json`

No MLflow, cada trial é um run filho com as métricas `llm_judge_*`, a curva de
treino e os arquivos do juiz em `judge/`.

## Cuidados

- **Sem vazamento para o eval final:** o HPO usa as **últimas** N perguntas da
  validação, e o `eval.py` usa as primeiras (`PREVIEW_COUNT + 300`). Se a
  validação for pequena demais, o script avisa que há sobreposição.
- **Ruído:** a nota é um inteiro de 0 a 10 em ~40 perguntas. Diferenças pequenas
  entre trials podem ser ruído. Olhe `llm_judge_std` antes de escolher.
- **Custo:** cada trial agora é treino + geração + N chamadas ao juiz.
- **Interrupção:** se o processo parar depois da geração, rode `--finish-pending`.
  Trials interrompidos antes disso viram `FAIL`.
- **Assinatura:** mudar o código, o juiz ou o número de perguntas exige outro
  `--study-name`, como no estudo por loss.
