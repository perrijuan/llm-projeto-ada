# Estudo de hiperparâmetros com Optuna e MLflow

`optuna.py` reutiliza o carregamento QLoRA de `qwen_core.py` e os dados de
`train.py`, mas salva os estudos em `saida/hpo/`. Não sobrescreve o adaptador,
os seeds ou as inferências do treino original. Cada trial é um novo processo,
com um modelo novo, seed fixo (42 por padrão), os mesmos dados de treino e
validação e um run filho no MLflow. Os processos são sequenciais para não
disputar a GPU nem carregar dois modelos simultaneamente.

O texto anexado sobre SGLang otimiza latência de **inferência**. Aqui o objetivo
é outro: minimizar a `eval_loss` ao final do **treinamento**, em toda a validação.
As 10 perguntas do `eval.py` não são usadas como objetivo do Optuna. Não há flags
ou cálculos de diferença entre respostas neste script.

## Instalação e execução

No ambiente existente do projeto:

```bash
cd /caminho/para/llm_ada_github
.venv/bin/python -m pip install -r requirements/hpo.txt
.venv/bin/python -m ada_llm.hpo.optuna --dry-run
.venv/bin/python -m ada_llm.hpo.optuna --n-trials 12
```

`--dry-run` não precisa de Optuna/MLflow, não carrega modelos e não cria estudo.
A execução real treina um modelo por trial, podendo levar bastante tempo.
O primeiro trial usa a configuração atual como referência: 1 época, `1e-4` e
warmup `0.05`. Os cinco primeiros trials concluídos usam exploração aleatória;
depois o sampler TPE usa os resultados anteriores. Não há pruning nesta versão:
todos os trials bem-sucedidos completam as épocas sorteadas.

## O que varia

| Parâmetro | Espaço inicial | O que permite investigar |
| --- | --- | --- |
| `num_train_epochs` | 1, 2, 3 | Exposição aos dados e possível overfitting |
| `learning_rate` | `5e-5` até `3e-4`, escala logarítmica | Intensidade das atualizações |
| `warmup_ratio` | 0, 0.03, 0.05, 0.10 | Aquecimento da taxa de aprendizado |
| `logging_steps` | Fixo em 5 | Frequência de observação das curvas |

Esses intervalos são uma proposta inicial para este projeto, não resultados
comprovados para o dataset. A documentação do TRL usa taxas próximas de `2e-4`
como referência para SFT com LoRA. O espaço inclui sua taxa atual de `1e-4`.
`logging_steps` não altera diretamente a fórmula de atualização dos pesos: é
um controle de observabilidade e overhead. Para incluir exatamente esse quarto
parâmetro na busca, execute um estudo separado:

```bash
.venv/bin/python -m ada_llm.hpo.optuna --study-name qwen-logging --n-trials 12 --tune-logging-steps
```

Nesse modo, `logging_steps` varia entre 5, 10 e 20. Use tempo e curvas para
estudar seu custo; não interprete associação com loss como efeito causal.
A métrica final de validação continua sendo o objetivo.

Uma segunda etapa opcional inclui regularização e scheduler:

```bash
.venv/bin/python -m ada_llm.hpo.optuna --study-name qwen-extended --n-trials 20 --extended
```

`--extended` adiciona `weight_decay` em 0, 0.01 e 0.05, e `lr_scheduler_type`
entre linear e cosine. Batch por GPU 1, acumulação 4, contexto 768, LoRA `r=4`,
alpha 4, dropout 0, módulos-alvo, quantização, otimizador e loss permanecem
iguais aos do projeto. Rank/dropout/batch são candidatos para estudos futuros;
não variam por padrão para evitar uma busca grande e confusão entre efeitos.

## O que o MLflow registra

Abra a interface local após instalar as dependências:

```bash
.venv/bin/mlflow ui --backend-store-uri sqlite:////caminho/para/llm_ada_github/saida/hpo/mlflow.db --host 127.0.0.1 --port 5000
```

Acesse http://127.0.0.1:5000 e selecione `ada-qlora-optuna`.
Cada execução da busca cria um run pai e cada trial cria um run filho.
O Trainer usa `report_to="mlflow"`, como no tutorial, para registrar parâmetros
e curvas durante o treino. O script também registra configuração completa do
SFT e LoRA, versões, tamanho dos conjuntos, `final_eval_loss`, tempo incluindo
carregamento e preparação do modelo (`training_wall_seconds`), pico de VRAM,
histórico e adaptador/tokenizer como artefatos. Não registra os pesos completos
do modelo base como artefatos de cada trial.

Para tentar também o empacotamento no flavor Transformers do tutorial:

```bash
.venv/bin/python -m ada_llm.hpo.optuna --n-trials 12 --log-transformers-model
```

Esse empacotamento depende da compatibilidade entre MLflow, Unsloth e a versão
do Qwen/Transformers. Se falhar, o run recebe uma tag com o erro; o adaptador
salvo e as métricas do trial continuam disponíveis. O empacotamento opcional
não foi validado com um treino real em GPU.

## Resultados, retomada e interpretação

Em `saida/hpo/qwen35-4b-hpo/`:

- `trial_0000/`, etc.: configuração, log, métricas, histórico e `adapter/`.
- `best_params.json`: menor loss final, parâmetros, run MLflow e pasta do trial.
- `trials.csv`: tabela de todos os trials, incluindo falhas.
- `history.html`, `parallel.html`, `slice.html`: gráficos interativos.
- `param_importances.json` e `importances.html`: importância estimada por fANOVA,
  quando há resultados suficientes e variabilidade para calculá-la.

Os bancos `optuna.db` e `mlflow.db` ficam em `saida/hpo/`; os artefatos locais do
MLflow ficam em `saida/hpo/mlartifacts/`. Se usar `--tracking-uri`, confirme que
o servidor pode acessar o diretório de artefatos configurado para o experimento;
o padrão foi feito para uso local.

Repita o comando com o mesmo nome para adicionar novos trials. `--n-trials`
significa **novos** trials, não o total desejado. O estudo confere hashes do
arquivo de dados e dos scripts, seed e espaço de busca; mudanças exigem outro
`--study-name`. Essa conferência não fixa revisões remotas do modelo nem garante
determinismo de todos os kernels CUDA. As versões são registradas por trial.
Se houver falha, veja `worker.log`: o trial falha e a busca segue para o próximo.

Como épocas diferentes usam quantidades diferentes de atualizações, a busca
compara também orçamentos de treino diferentes. Ela não demonstra causalidade.
Com poucos trials, importâncias são exploratórias; confirme as melhores
configurações em novas repetições com seeds diferentes e conjuntos consistentes.
A `eval_loss` usa o formato de texto e a máscara de loss atuais do projeto;
não é uma pontuação exclusiva de qualidade das respostas geradas.

A validação será consultada repetidamente pela busca. Reserve um teste separado
para avaliar uma configuração escolhida; não use esse teste para escolher
hiperparâmetros. O script mantém a divisão 90/10 atual e não cria esse terceiro
conjunto automaticamente. `eval.py` continua apontando para o adaptador do treino
original, não muda automaticamente para o melhor trial. `best_params.json`
aponta a pasta correta do adaptador escolhido.

Como o usuário pediu o nome `optuna.py`, o script importa explicitamente o pacote
instalado sem confundi-lo com o arquivo local. Para usar Optuna em outros scripts
desta mesma pasta, evite um simples `import optuna`: esse nome local pode ocultar
o pacote. Em código reutilizável, prefira futuramente o nome `tune.py`.

## Referências

- [Tutorial MLflow de QLoRA e PEFT](https://mlflow.org/docs/latest/ml/deep-learning/transformers/tutorials/fine-tuning/transformers-peft/)
- [MLflow com Optuna e runs pai/filho](https://mlflow.org/docs/latest/ml/getting-started/hyperparameter-tuning)
- [Hugging Face: busca de hiperparâmetros e reinicialização por trial](https://huggingface.co/docs/transformers/en/hpo_train)
- [TRL: taxas de aprendizado com PEFT](https://huggingface.co/docs/trl/main/peft_integration)
- [Optuna: persistência de estudos](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.create_study.html)
- [Optuna: importâncias](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.importance.get_param_importances.html)
