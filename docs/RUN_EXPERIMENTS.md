# Experimentos com limite total e seleção do melhor trial

A adaptação fica exclusivamente em `run_experiments.py`. O arquivo usa o
`optuna.py` existente, sem alterar treino, avaliação ou espaço de busca.

```bash
cd /caminho/para/llm_ada_github
# Conferir o plano sem GPU, sem consultar banco e sem criar arquivos:
.venv/bin/python -m ada_llm.experiments.run_experiments --experiments 20 --dry-run
# Executar até 20 tentativas no total:
.venv/bin/python -m ada_llm.experiments.run_experiments --experiments 20
```

As dependências são as mesmas de `optuna.py`, em `requirements/hpo.txt`, além do
ambiente de treino já instalado. Para mudar o padrão no código, altere
`DEFAULT_EXPERIMENTS = 20` no início do script.

`--experiments` é um limite de tentativas **totais** no estudo, incluindo falhas:
se já existem 8 tentativas e você pede 20, são iniciadas somente outras 12.
Se já existem 20 ou mais, o script apenas recupera o melhor trial. Para continuar
até 30, execute novamente com `--experiments 30`. Trials enfileirados ainda não
iniciados não consomem uma tentativa; trials em execução contam para o limite.
Execute um único controlador por estudo; cada treino já roda sequencialmente em
um processo separado, conforme o `optuna.py` existente.

Por padrão, o estudo se chama `qwen35-4b-experiments`. Um nome diferente cria
outro estudo:

```bash
.venv/bin/python -m ada_llm.experiments.run_experiments --experiments 30 --study-name busca-extended --extended
```

A busca padrão varia épocas, learning rate e warmup. `--extended` acrescenta
weight decay e scheduler. Para detalhes dos intervalos, veja `HPO.md`.
A retomada verifica a assinatura do estudo existente: se dados, código, seed ou
espaço mudarem, escolha outro nome. Não apague bancos ou resultados para retomar.

Ao concluir, o script escolhe o `study.best_trial`: o trial concluído com a menor
`final_eval_loss` na validação. Trials com falha não participam da seleção.
O adaptador desse trial já foi treinado; não há outro treino automático.
O script mostra seu número, loss, hiperparâmetros e caminho do adaptador.

O resultado principal fica em:

```text
saida/hpo/qwen35-4b-experiments/best_trial.json
```

Esse JSON contém `trial`, `final_eval_loss`, `params` (incluindo os parâmetros
fixos enviados ao treino), `sampled_params`, `seed`, `adapter_dir`, `trial_dir`,
`full_config` e `mlflow_run_id`. `full_config` aponta o `trial_config.json`
original; o ambiente e as configurações adicionais continuam nos artefatos
produzidos pelo fluxo existente. `adapter_dir` aponta para o adaptador vencedor,
sem copiar pesos ou substituir o adaptador de `train.py`.

Os arquivos `best_params.json`, `trials.csv`, gráficos e registros MLflow seguem
sendo produzidos pelo `optuna.py` durante a busca. O `eval.py` continua usando a
pasta configurada nele; não muda automaticamente para o vencedor.

Se todas as tentativas falharem, o programa informa que não há best trial e
termina com código 1. Consulte `worker.log` nas pastas dos trials. O melhor trial
é o melhor entre os experimentos concluídos, e não uma garantia de ótimo global.
