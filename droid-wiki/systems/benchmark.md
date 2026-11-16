# Benchmark

Contribuidores ativos: perii

## Propósito

Mede quanto tempo cada etapa do treino e da avaliação leva, sem mudar o que elas fazem. Cada execução de `train` ou `eval` gera uma pasta com JSON, relatório em texto e gráficos.

## Estrutura

```
llm_ada/benchmark/
├── benchmark.py         classe Benchmark, benchmark_run, instrument_trainer, relatório, CLI
└── benchmark_plots.py   gráficos matplotlib (backend Agg)
```

## Principais partes

| Nome | Arquivo | O que faz |
|---|---|---|
| `Benchmark` | `llm_ada/benchmark/benchmark.py` | Context manager de uma execução; `phase(nome)` e `step(samples, tokens)` cronometram blocos |
| `benchmark_run(mode, output_dir)` | `llm_ada/benchmark/benchmark.py` | Cria `output_dir/benchmarks/<mode>_<data>_<id>/`, grava `<mode>.json`, `report.txt` e `assets/*.png` |
| `instrument_trainer(trainer, bench)` | `llm_ada/benchmark/benchmark.py` | Envolve métodos do `Trainer` para medir passos, avaliação e checkpoints |
| `cuda_synchronize` | `llm_ada/benchmark/benchmark.py` | Sincroniza a GPU nas fronteiras, só se o `torch` já foi importado |
| `stats` | `llm_ada/benchmark/benchmark.py` | Contagem, total, média, p95 (interpolação linear), mínimo e máximo |
| `render_run` / `load_runs` | `llm_ada/benchmark/benchmark.py` | Relatório em texto; aceita também o JSON antigo de geração (prefill/decode) |
| `save_pngs` | `llm_ada/benchmark/benchmark_plots.py` | Curva de latência por step, total por fase e comparação entre execuções |

## Como funciona

```mermaid
sequenceDiagram
    participant S as train.py / eval.py
    participant R as benchmark_run
    participant B as Benchmark
    S->>R: with benchmark_run("eval", pasta)
    R->>B: __enter__ (marca início)
    S->>B: with bench.phase("base_generation")
    S->>B: with bench.step(samples=1)
    S-->>R: fim ou exceção
    R->>B: __exit__: grava eval.json (status completed/failed)
    R->>R: report.txt + assets/*.png
    R-->>S: exceção original é repassada
```

Cuidados ao ler os números:

- As fases são inclusivas e podem se sobrepor. Não some os totais.
- No treino, um step é um microbatch (`training_step`), não uma atualização do otimizador. Com `gradient_accumulation_steps=4`, uma atualização tem 4 steps.
- Na avaliação, um step é uma resposta gerada. Métricas não fazem parte do step.
- `peak_rss_bytes` é o pico de RAM do processo inteiro, não VRAM.
- Execuções com erro são salvas com `status: "failed"` e o erro é repassado.
- Falha ao gerar relatório ou gráfico só imprime aviso; não esconde o erro original nem derruba um treino que deu certo.

## Uso direto

```bash
python -m llm_ada.benchmark.benchmark saida/qwen35-4b-medpt/benchmarks --plots
python -m llm_ada.benchmark.benchmark_plots saida/qwen35-4b-medpt/benchmarks
```

## Integração

Usado por [Treino](treino.md) e [Avaliação](avaliacao.md). O [HPO](hpo.md) não usa o benchmark; ele mede tempo e VRAM por conta própria e manda para o MLflow.

## Onde mexer

Para medir uma etapa nova, envolva o bloco com `bench.phase("nome")`. O modo só aceita `"train"` ou `"eval"`, então um modo novo exige mudar `Benchmark.__init__` e `load_runs`.

## Arquivos principais

| Arquivo | Função |
|---|---|
| `llm_ada/benchmark/benchmark.py` | Medição, relatório e CLI |
| `llm_ada/benchmark/benchmark_plots.py` | Gráficos |
| `tests/test_benchmark.py` | 6 testes: fases aninhadas, trainer, as duas rodadas do eval, treino com modelo falso, relatórios e falhas |
