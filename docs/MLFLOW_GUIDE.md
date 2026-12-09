# Como o MLflow funciona neste projeto

Optuna sugere hiperparâmetros e escolhe o melhor trial. O Trainer executa o treino
e calcula a loss. MLflow registra as configurações, curvas e arquivos para você
acompanhar e comparar as execuções. A menor `final_eval_loss` continua sendo o
objetivo; não há avaliação automática da qualidade semântica das respostas.

## Organização das execuções

1. `run_experiments.py` calcula quantas tentativas faltam para o limite total.
2. `optuna.py` configura o experimento `ada-qlora-optuna` e abre um run pai para
   aquela execução da busca. Retomar a busca cria outro pai no mesmo experimento.
3. Cada trial abre um run filho (`nested=True`). O processo principal envia seu
   `run_id` para o worker que realmente carrega o modelo e treina.
4. O worker reabre exatamente esse run. `report_to="mlflow"` ativa o callback do
   Transformers: ele registra os parâmetros do Trainer e suas curvas de loss,
   learning rate e avaliação durante o treino. Não é preciso chamar `autolog()`.
5. No final são registrados `final_eval_loss`, tempo de carregamento/preparação/
   treino/avaliação e pico de VRAM, além do histórico, resultado e adaptador.
6. Optuna usa a loss final para selecionar `best_trial`. MLflow também recebe
   os gráficos e o resumo da busca; `run_experiments.py` salva `best_trial.json`.

A avaliação final de cada trial reaproveita a loss registrada na última avaliação
por época. O código não chama outra avaliação completa apenas para registrar essa
métrica. O `eval.py` separado continua gerando respostas base/QLoRA em arquivos;
ele não usa automaticamente MLflow nem passa a avaliar o best trial sozinho.

## O que foi simplificado

`mlflow_tracking.py` concentra quatro operações:

- `configure_tracking`: configura SQLite, diretório de artefatos e experimento.
- `trial_run`: conecta o worker ao run filho e desativa criação/upload duplicados
  pelo callback do Trainer.
- `log_trial_setup`: salva snapshots SFT/LoRA e versões das bibliotecas.
- `log_trial_results`: registra métricas finais, histórico e adaptador; mantém o
  empacotamento opcional em `--log-transformers-model`.

O worker fica com esta organização (esquema; construção do trainer omitida):

```python
with trial_run(config, len(train_data), len(eval_data)):
    # Carrega modelo e cria SFTTrainer com report_to="mlflow".
    log_trial_setup(args, model)
    result = trainer.train()
    # Calcula metrics e salva os arquivos locais.
    log_trial_results(metrics, output, trainer, tokenizer)
```

A refatoração concentra a infraestrutura; não remove os registros existentes.
A configuração de cada trial e as contagens dos dados são gravadas ao entrar no
contexto, antes de carregar o modelo. As bibliotecas de treino continuam sendo
importadas após o Unsloth. MLflow é importado apenas quando necessário, portanto
`--dry-run` continua funcionando sem ele.

Os padrões que você ajustou, como a quantidade de experimentos e o seed no
`run_experiments.py`, não são alterados por essa refatoração.

## Diferença em relação ao tutorial DataCamp

O tutorial mostra `set_experiment`, `start_run`, `log_param`, `log_metric` e uma
etapa com `mlflow.evaluate()`. Aqui essas mesmas operações de tracking são usadas
para vários treinos isolados em processos, com runs pai/filho e retomada de estudos.
Por isso há infraestrutura adicional em comparação com os exemplos didáticos.

Para avaliar respostas geradas contra referências, a documentação atual de GenAI
apresenta `mlflow.genai.evaluate(data=..., scorers=...)`. Essa etapa precisa de
critérios explícitos de avaliação. Uma loss menor e uma resposta semanticamente
correta são medições diferentes. Esta mudança simplifica o tracking; não adiciona
juízes externos nem troca o objetivo do Optuna.

## Arquivos e interface

- `saida/hpo/optuna.db`: estudos e trials do Optuna.
- `saida/hpo/mlflow.db`: parâmetros, métricas, tags e runs do MLflow.
- `saida/hpo/mlartifacts/`: arquivos associados aos runs.
- `saida/hpo/<estudo>/trial_XXXX/adapter/`: adaptador original de cada trial.

```bash
cd /caminho/para/llm_ada_github
.venv/bin/mlflow ui --backend-store-uri sqlite:////caminho/para/llm_ada_github/saida/hpo/mlflow.db --host 127.0.0.1 --port 5000
```

Abra http://127.0.0.1:5000 e selecione `ada-qlora-optuna`. Selecione os runs filhos
para comparar `eval_loss`, `final_eval_loss`, tempo e parâmetros. Os runs pais
agrupam as tentativas e contêm os resumos e gráficos.

O projeto verifica os hashes do código na retomada. Depois da refatoração, use um
novo nome de estudo, por exemplo:

```bash
.venv/bin/python -m ada_llm.experiments.run_experiments --experiments 20 --study-name qwen-mlflow-v2 --dry-run
.venv/bin/python -m ada_llm.experiments.run_experiments --experiments 20 --study-name qwen-mlflow-v2
```

Os estudos e artefatos antigos permanecem disponíveis; eles não são migrados nem
apagados. Os testes usam treinos simulados e um banco MLflow real em diretório
temporário. Nenhum treino real de GPU foi executado para esta refatoração.

## Referências consultadas

- [DataCamp: avaliação de LLMs com MLflow](https://www.datacamp.com/pt/tutorial/evaluating-llms-with-mlflow)
- [MLflow: runs pai e filho em busca de hiperparâmetros](https://mlflow.org/docs/latest/ml/traditional-ml/tutorials/hyperparameter-tuning/part1-child-runs/)
- [Transformers: MLflowCallback e suas configurações](https://huggingface.co/docs/transformers/main_classes/callback#transformers.integrations.MLflowCallback)
- [MLflow: avaliação de LLMs e agentes](https://mlflow.org/docs/latest/genai/eval-monitor/)
- [API oficial de mlflow.genai.evaluate](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.genai.html)

Também foi verificado o callback efetivamente instalado no ambiente do projeto:
MLflow 3.17.2 e Transformers 5.17.0 no momento da revisão.
