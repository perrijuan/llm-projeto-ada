# Cronograma: Qwen 9B (Optuna + fine-tuning) até a reunião de quinta

Plano de ter 01/12 a qui 03/12/2026. Os horários são estimativas: ajuste depois de medir o primeiro trial. O horário da reunião (14h) é um exemplo.

```mermaid
gantt
    title Qwen 9B: Optuna + fine-tuning até a reunião
    dateFormat YYYY-MM-DD HH:mm
    axisFormat %d/%m %Hh
    section Ter 01/12
    Checar warmup_ratio e versões        :a1, 2026-12-01 09:00, 1h
    Dry-run do finetuning_optuna_9b      :a2, after a1, 30m
    Optuna 9B, 12 trials (noite)         :crit, a3, after a2, 14h
    section Qua 02/12
    Conferir estudo e best_params        :b1, 2026-12-02 09:00, 1h
    Re-treino com seeds 42, 43, 44       :crit, b2, after b1, 6h
    eval.py com juiz em cada seed        :b3, after b2, 3h
    section Qui 03/12
    analise/analyze.py e gráficos        :c1, 2026-12-03 08:00, 2h
    Resumo para a reunião                :c2, after c1, 1h
    Reunião                              :milestone, m1, 2026-12-03 14:00, 0m
```

## Pontos de atenção

- **Antes de tudo:** se o `warmup_ratio` quebrar na versão instalada do Transformers, todos os treinos falham.
- **Terça à noite:** se o primeiro trial passar de ~1h10, 12 trials não cabem na noite. Use `--n-trials 8`.
- **Prazo apertado:** sem o juiz até quarta à noite, leve para a reunião só a loss e a variação entre seeds, e diga que a qualidade ainda não foi medida.

## Comandos

```sh
python finetuning_optuna_9b.py --dry-run
python finetuning_optuna_9b.py --n-trials 12 --final-seeds 42,43,44
```
