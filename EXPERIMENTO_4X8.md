# Experimento 4x8: Qwen3.5 4B contra Qwen3.5 9B

O objetivo é comparar o desempenho de dois tamanhos de modelo com **o mesmo
código de busca de hiperparâmetros** (`optuna.py` + MLflow) e **a mesma métrica
do Optuna** (`final_eval_loss`, a perda de validação ao fim do treino).

| Rótulo | Modelo | Estudo Optuna |
| --- | --- | --- |
| `qwen35-4b` | `unsloth/Qwen3.5-4B` (modelo atual do projeto) | `exp4x8-qwen35-4b` |
| `qwen35-9b` | `unsloth/Qwen3.5-9B` | `exp4x8-qwen35-9b` |

Não existe um Qwen3.5 de 8B. O 9B é o tamanho seguinte da mesma família, com o
mesmo tokenizer e o mesmo template de chat. Assim, a comparação isola o efeito do
tamanho do modelo.

## O que fica igual nos dois estudos

- Dados, divisão treino/validação, contexto (`MAX_LENGTH`) e LoRA (`qwen_core.py`)
- Espaço de busca, sampler TPE, tentativa inicial (baseline) e objetivo (`final_eval_loss`)
- **Semente** (42 por padrão): como o TPE usa a mesma semente e o mesmo espaço,
  os dois estudos testam os mesmos hiperparâmetros nas primeiras tentativas. Isso
  permite comparar os modelos par a par. Quando o TPE começa a usar os resultados,
  cada estudo segue o próprio caminho, e é aí que aparece "como o Optuna age" em
  cada modelo.

A única diferença é o modelo base, passado ao `optuna.py` pela nova opção `--model-id`.

## Como executar

```bash
python experimento_4x8.py --dry-run            # mostra os dois comandos do optuna.py
python experimento_4x8.py --n-trials 12        # 12 tentativas por modelo: 4B primeiro, depois 9B
python experimento_4x8.py --only-report        # refaz só a comparação
```

A execução pode ser interrompida e retomada: o script conta as tentativas que cada
estudo já tem e só roda as que faltam. Os modelos rodam um de cada vez, na mesma GPU.

Também é possível rodar um modelo isolado direto no `optuna.py`:

```bash
python optuna.py --model-id unsloth/Qwen3.5-9B --study-name exp4x8-qwen35-9b --output-dir saida/exp4x8 --n-trials 12
```

## O que a comparação mostra

Os resultados ficam em `saida/exp4x8/comparacao/`:

| Arquivo | Conteúdo |
| --- | --- |
| `resumo.md` | Tabela lado a lado dos dois modelos (pronta para o relatório) |
| `resumo.json` | Os mesmos números, em formato de máquina |
| `tentativas.csv` | Uma linha por tentativa: modelo, perda, tempo, VRAM e hiperparâmetros |
| `historico_otimizacao.html` | Perda de cada tentativa e a melhor até ali, para os dois modelos |
| `perda_vs_tempo.html` | Qualidade contra custo: perda × minutos de treino |

Métricas do `resumo.md`:

- **Qualidade:** melhor perda, mediana da perda e hiperparâmetros vencedores
- **Comportamento do Optuna:** em que tentativa cada estudo achou o seu melhor resultado
- **Custo:** minutos por tentativa, minutos por época, horas de GPU no estudo e pico de VRAM

No MLflow (`saida/exp4x8/mlflow.db`, experimento `ada-exp-4x8`) ficam:
- os dois estudos, cada um com um run pai e os runs filhos de cada tentativa (curvas, parâmetros e adaptador);
- um run `exp4x8-comparacao` com as métricas resumidas e os arquivos acima.

```bash
mlflow ui --backend-store-uri sqlite:///saida/exp4x8/mlflow.db
```

## Cuidados na leitura

- **A perda só compara modelos da mesma família.** A perda é medida em tokens. Como
  4B e 9B têm o mesmo tokenizer, a comparação é justa. Com outra família, não seria.
- **Perda menor não garante resposta mais correta.** Depois da busca, vale avaliar o
  melhor adaptador de cada modelo com o `eval.py` (BERTScore e LLM as a Judge).
- **Uma semente só.** Diferenças pequenas, na ordem de 0,01, podem ser ruído. Para
  confirmar, repita as melhores configurações de cada modelo com outras sementes.
- **VRAM.** O 9B em 4 bits precisa de bem mais memória que o 4B. Se faltar memória,
  o trial aparece como `FAIL`, e o motivo fica no `worker.log` da tentativa. Nesse
  caso, reduza o rank do LoRA ou o `MAX_LENGTH`. Como isso muda o código, use outro
  nome de estudo.

## Fine-tuning isolado do 9B (`finetune_9b.py`)

A busca do Optuna leva cerca de 7 horas. Para ter logo um 9B treinado e avaliável,
o `finetune_9b.py` faz **um único fine-tuning**, fora do Optuna. Por padrão, usa a
melhor configuração do Experimento 6: 2 épocas, learning rate 2,5e-4, aquecimento
0,03, decaimento cosine e semente 42.

```bash
python finetune_9b.py --dry-run          # configuração + VRAM livre agora
python finetune_9b.py                    # treina e grava em saida/qwen35-9b-medpt/
python eval.py --modelo-dir saida/qwen35-9b-medpt   # BERTScore + LLM as a Judge no 9B
```

Ele grava os mesmos arquivos que o `train.py` grava para o 4B: adaptador,
tokenizer, `seed.txt`, métricas, `comparisons.json` e `benchmarks/`. Por isso o
`eval.py` funciona igual nos dois. Os hiperparâmetros usados ficam em
`finetune_config.json`.

**Rodando junto com o Optuna:** os dois processos dividem a mesma GPU. Antes de
carregar o modelo, o script confere a VRAM livre e para com uma mensagem clara se
houver menos de 12 GiB (`--min-free-vram`). Assim, ele não derruba a busca que
está rodando. Numa placa de 16 GiB com uma tentativa do Optuna em andamento,
provavelmente não haverá memória: nesse caso, use `--gpu 1` se houver uma segunda
placa, ou rode o fine-tuning quando a busca terminar.

O contrário também pode acontecer: se o fine-tuning começar num intervalo entre
duas tentativas, a tentativa seguinte do Optuna pode ficar sem memória e terminar
como `FAIL`.
