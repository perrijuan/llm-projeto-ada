> Cópia para Git: veja [GITHUB.md](docs/GITHUB.md) para instalação e [LISTA_DE_CODIGOS.md](docs/LISTA_DE_CODIGOS.md) para arquivos e comandos.

# Qwen 3.5 4B com Unsloth

Exemplo simples de fine-tuning textual com LoRA e o dataset Excel local.
Adaptado do [tutorial da DataCamp](https://www.datacamp.com/tutorial/fine-tuning-qwen3-6)
para `unsloth/Qwen3.5-4B`, seguindo o
[guia oficial do Unsloth](https://unsloth.ai/docs/models/qwen3.5/fine-tune).

`unsloth/Qwen3.5-4B` é a distribuição Unsloth da versão pós-treinada para
conversar e seguir instruções, publicada sem o sufixo `Instruct`.

O tutorial original usa Qwen 3.6. A configuração atual carrega os pesos em
4 bits (`load_in_4bit=True`) e usa BF16 nos cálculos do treino com LoRA.
O modelo é multimodal,
mas `text_only=True` carrega o caminho de linguagem para este treino textual.

## Instalação e execução

Use Python 3.10 ou superior e uma GPU NVIDIA com CUDA e suporte a BF16.
O consumo de VRAM depende do contexto, batch e ambiente.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Instale primeiro `torch` e `torchvision` usando o comando adequado à sua GPU no
[seletor oficial do PyTorch](https://pytorch.org/get-started/locally/).
Depois execute:

```bash
python -m pip install -U -r requirements.txt
python -m llm_ada.treino.train
```

`python -m llm_ada.treino.unslooth` executa o mesmo fluxo. O arquivo `requiriments.txt` também
continua funcionando, mas o nome padrão é `requirements.txt`.
A primeira execução baixa o modelo do Hugging Face e lê `dataset/dataset.xlsx`. Se necessário,
configure `HF_TOKEN` no ambiente; não coloque tokens no código.

## Organização

```
llm_ada/
├── dados/data_clean.py           leitura do Excel, divisão dos dados e chat template
├── modelo/qwen_core.py           carregamento, adaptadores LoRA e geração
├── treino/train.py               configurações e sequência do treino
├── treino/unslooth.py            entrada alternativa para o treino
├── avaliacao/eval.py             respostas do base em 4 bits e do base + adaptador, com BERTScore e juiz
├── benchmark/benchmark.py        tempos e relatórios de treino e avaliação
├── benchmark/benchmark_plots.py  gráficos do benchmark
└── hpo/                          optuna.py, run_experiments.py e mlflow_tracking.py
docs/                             GITHUB, HPO, MLFLOW_GUIDE, RUN_EXPERIMENTS e LISTA_DE_CODIGOS
tests/                            testes sem GPU
dataset/ e saida/                 ficam na raiz do repositório
```

Execute os módulos a partir da raiz do repositório com `python -m`, por exemplo
`python -m llm_ada.treino.train`.

Altere as constantes no início de `llm_ada/treino/train.py` para ajustar modelo, arquivo, proporção de avaliação,
contexto e pasta de saída. Os hiperparâmetros estão diretamente no `SFTConfig`;
rank e camadas do LoRA ficam em `load_model`, em `llm_ada/modelo/qwen_core.py`.

`SEED = None` sorteia um seed por execução. Esse mesmo valor é usado na divisão
dos dados, na inicialização do LoRA e no trainer. Ele aparece no terminal e fica
salvo em `seed.txt` na pasta de saída. Para reutilizá-lo, defina `SEED` com o
inteiro salvo. Isso ajuda a reproduzir o experimento; resultados idênticos também
dependem do hardware e das versões das bibliotecas. O arquivo é atualizado a
cada execução na mesma pasta de saída.

O fluxo lê a primeira aba de `dataset/dataset.xlsx`, usando as colunas `question`
e `answer`. Usa todos os pares preenchidos, sem limite de amostragem nem filtros
de comprimento do MedQuad. Remove apenas espaços externos, preservando parágrafos.
`EVAL_RATIO = 0.10` reserva 10% para avaliação e o restante para treino, com
arredondamento para o inteiro mais próximo e pelo menos um exemplo em cada parte.
O programa informa os tamanhos reais ao iniciar, gera três respostas iniciais,
treina uma época e repete as mesmas perguntas.
Treino e geração usam o chat template nativo do tokenizer, sem prompt personalizado,
mensagem de sistema ou instruções adicionais. Cada exemplo contém apenas a pergunta
como `user` e a resposta do dataset como `assistant`:

```python
messages = [
    {"role": "user", "content": example["Question"]},
    {"role": "assistant", "content": example["Answer"]},
]
```

`apply_chat_template` adiciona os tokens e delimitadores do próprio Qwen.
Usamos `add_generation_prompt=False` no treino, pois a resposta já está presente;
na inferência usamos `True` para iniciar a resposta do modelo, conforme a
[documentação do Transformers](https://huggingface.co/docs/transformers/chat_templating).
Mantemos `enable_thinking=False` para treinar com respostas diretas,
sem exemplos de raciocínio. Essa opção seleciona o modo sem raciocínio do
[Qwen 3.5](https://huggingface.co/Qwen/Qwen3.5-4B); não acrescenta instruções ao usuário.
O idioma do conteúdo é o das perguntas e respostas da planilha.

O treino calcula a perda sobre toda a conversa, como no tutorial.
Respostas longas podem ser truncadas pelo limite de 768 tokens.

Os resultados ficam em `saida/qwen35-4b-medpt/`: adaptador LoRA, tokenizer,
checkpoints, métricas de treino/avaliação, `comparisons.json` e `comparisons.txt`.
Cada registro de `comparisons.json` contém `pergunta`, `resposta_inferencia`
(resposta depois do treino), `resposta_antes_do_fine_tuning`, `resposta_dataset`
e `seed`. As mesmas perguntas de avaliação são usadas antes e depois do treino,
com o modelo em `eval()`. A comparação também é exibida no terminal e salva em
`comparisons.txt`, com separadores e blocos para cada resposta, sem cortar os
textos. `PREVIEW_COUNT` controla quantas perguntas são comparadas (padrão: 3).
O adaptador requer o modelo base para uso posterior; não é um modelo completo.
Não há publicação automática no Hugging Face.

Este exemplo é educacional e não valida o modelo para uso clínico.

## Respostas do modelo quantizado com e sem fine-tuning

Depois do treino, execute:

```bash
python -m llm_ada.avaliacao.eval --dry-run
python -m llm_ada.avaliacao.eval
```

O primeiro comando confere a seleção sem carregar o modelo. O segundo
recupera a divisão usando `seed.txt` e exclui
as prévias registradas em `comparisons.json`. São usadas até 10 perguntas restantes da
parte de avaliação, as mesmas nas duas rodadas (até 20 respostas geradas).
O limite é definido por `EVAL_QUESTION_LIMIT = 10` em `eval.py`; o conjunto de treino não entra nesta inferência.
Mantenha o dataset e `EVAL_RATIO` iguais aos do treino original. O script confere
as prévias recuperadas e interrompe se elas não corresponderem aos registros salvos.

O script executa duas rodadas completas, nesta ordem:

1. Carrega o modelo base indicado no `adapter_config.json`, em 4 bits, **sem
   adaptador**, e gera todas as respostas selecionadas. Salva cada resposta em
   `saida/qwen35-4b-medpt/eval_base_predictions.jsonl`.
2. Libera o primeiro modelo da memória e carrega o adaptador treinado de
   `saida/qwen35-4b-medpt/` sobre o modelo base em 4 bits. Responde às mesmas
   perguntas, na mesma ordem, e grava as respostas em
   `saida/qwen35-4b-medpt/eval_comparisons.jsonl` e
   `saida/qwen35-4b-medpt/eval_comparisons.csv` (UTF-8 com BOM para Excel).

As duas rodadas usam o mesmo seed, template nativo sem raciocínio, geração sem
amostragem e limite de 160 novos tokens. O modelo base é carregado sem chamar
`get_peft_model`; somente a segunda rodada aplica o LoRA aprendido com QLoRA.
Nenhuma etapa deste script treina ou atualiza pesos.

Cada registro contém `indice_avaliacao` (posição original, a partir de 1),
`pergunta`, `resposta_base`, `resposta_qlora`,
`resposta_dataset`, `seed`, `modelo_base`, `quantizacao_bits`
e `max_new_tokens`. Cada linha do JSONL contém um objeto com as respostas base
e QLoRA em campos separados. O script apenas gera e salva os textos, sem comparar
as respostas nem calcular flags de mudança.

Os três arquivos não são sobrescritos; uma nova execução exige mover os anteriores.
Se houver interrupção, as respostas já gravadas permanecem nos arquivos. A primeira
rodada fica preservada mesmo se a segunda falhar. O script não retoma execuções
parciais nem calcula métricas de qualidade. A geração completa requer concluir
as duas rodadas. Os antigos `eval_predictions.*`, se existirem, são preservados.

## Verificação local

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q llm_ada
```

Os testes de preparação dos dados não exigem GPU nem download do modelo.
As dependências têm limites amplos e não representam um ambiente congelado;
após validar o treino na sua GPU, registre as versões instaladas.


## Busca de hiperparâmetros

O novo `optuna.py` executa trials QLoRA independentes e registra parâmetros,
curvas, métricas e adaptadores no MLflow. Para usar a nota do LLM as a Judge como objetivo, veja
[HPO_JUDGE.md](docs/HPO_JUDGE.md). Veja [HPO.md](docs/HPO.md) para instalação,
espaços de busca, comandos, retomada e interpretação dos resultados.
As dependências opcionais estão em `requirements-hpo.txt`.

## Benchmark automático de treino e avaliação

`python -m llm_ada.treino.train` e `python -m llm_ada.avaliacao.eval` agora registram tempos automaticamente.
Cada execução cria uma pasta exclusiva dentro de
`saida/qwen35-4b-medpt/benchmarks/train_<data>_<id>/` ou
`saida/qwen35-4b-medpt/benchmarks/eval_<data>_<id>/`, com:

- `train.json` ou `eval.json`: tempos brutos, contagens, metadados e status.
- `report.txt`: tempo total, média e p95 dos passos, taxas e tempos por etapa.
- `assets/*.png`: curva de latência, tempo por etapa e comparação de duração.

O treino mede importações/inicialização das bibliotecas, leitura do dataset,
carregamento do modelo, prévias antes/depois, preparação/tokenização do trainer,
forward/backward, avaliações automáticas e explícitas, checkpoints e salvamento
final. Forward e backward são medidos juntos pelo método `training_step` do
trainer; o benchmark não substitui os cálculos internos do Unsloth.
Cada step de treino é um **microbatch**, não uma atualização do otimizador:
com `gradient_accumulation_steps=4`, uma atualização pode envolver quatro steps
medidos. O tempo `trainer_train_total` também inclui avaliações e checkpoints
executados dentro de `trainer.train()`; os tempos aninhados se sobrepõem.

A avaliação mede seleção dos dados, importações, carregamento de cada modelo,
tempo por resposta nas rodadas base/QLoRA, persistência dos resultados e liberação
de memória. Cada step é uma resposta concluída e conta uma amostra. A taxa de
respostas/s usa todo o tempo da execução, incluindo carregamento dos modelos.
`--dry-run` continua apenas conferindo os dados, sem criar benchmark.

O gráfico e relatório não estimam TTFT, prefill, decode por token ou tokens/s
para estes fluxos: não há medições dessas fronteiras no código atual. Os JSONs
antigos de geração com essas métricas continuam aceitos pelos comandos de relatório.
A contagem de amostras/tokens do treino não é inferida a partir do batch configurado;
quando não medida, a taxa aparece como `n/a`.

Para comparar todas as execuções ou regenerar relatórios/gráficos:

```bash
python -m llm_ada.benchmark.benchmark saida/qwen35-4b-medpt/benchmarks --plots
python -m llm_ada.benchmark.benchmark_plots saida/qwen35-4b-medpt/benchmarks
```

Os comandos procuram JSONs recursivamente e identificam cada execução pelo caminho
relativo. `benchmark.py` também aceita um caminho opcional para o relatório:
`python -m llm_ada.benchmark.benchmark DIRETORIO resultado.txt`.
Matplotlib está em `requirements.txt`; sem ele, a execução continua salvando JSON
e texto, e os gráficos podem ser gerados depois.

Os tempos incluem aquecimento/compilação encontrados dentro da execução. Em CUDA,
há sincronização nas fronteiras medidas para aguardar os kernels: isso ajuda a
atribuir tempos, mas pode reduzir a sobreposição de operações e acrescentar custo.
`peak_rss_bytes` é o pico de RAM de toda a vida do processo, não VRAM nem memória
exclusiva de uma etapa. Fases com nomes diferentes podem se sobrepor; não some seus
totais para obter a duração da execução. Execuções interrompidas por exceções
salvam `status=failed`; passos incompletos não entram nas taxas.

Os arquivos de respostas anteriores mantêm a proteção contra sobrescrita do
`eval.py`. A instrumentação não altera os hiperparâmetros nem executa treino durante
a geração dos gráficos. O fluxo separado de busca em `optuna.py` não é instrumentado
por estas entradas de `train.py`/`eval.py`.

## Avaliação de Métricas (BERTScore e LLM as a Judge)

O script eval.py agora inclui avaliação automática das respostas utilizando duas abordagens:

BERTScore: Mede a similaridade semântica (Precision, Recall e F1) entre a resposta gerada e a resposta de referência do dataset, configurado para o idioma português (lang='pt').

LLM as a Judge: Utiliza um segundo modelo de linguagem para avaliar a resposta candidata contra a de referência, atribuindo uma nota e justificando a decisão.

Pré-requisitos para Avaliação (LLM as a Judge):
Para que a avaliação com LLM as a Judge funcione, é obrigatório ter o Ollama instalado e rodando na sua máquina. O avaliador utiliza a API local do Ollama para consultar o modelo Atla Selene 1 Mini (8B), sem enviar seus dados para fora.

Antes de rodar o eval.py, baixe o modelo de juiz no terminal: ollama pull atla/selene-mini

Certifique-se de que instalou as dependências corretas (as bibliotecas bert-score e ollama foram incluídas em requirements.txt). Os resultados finais, incluindo as notas do juiz e os scores de semântica, são gravados lado a lado no arquivo eval_comparisons.csv.
