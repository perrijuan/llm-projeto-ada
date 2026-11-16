# Oportunidades de limpeza

## Problemas na avaliação

| Problema | Onde | Efeito |
|---|---|---|
| `bert-score` e `ollama` fora do `requirements.txt` | `requirements.txt` | Num ambiente novo, o `eval.py` nem abre. O README diz o contrário |
| Erro do juiz vira nota 0 | `LLMJudge.avaliar_pergunta`, `llm_ada/avaliacao/eval.py:81` | Ollama desligado puxa a média para baixo sem aviso |
| `int(nota)` | `llm_ada/avaliacao/eval.py:78` | 7.5 vira 7; `"8/10"` vira 0 |
| BERTScore sem `rescale_with_baseline` | `BertScore.__init__` | Valores numa faixa estreita, difíceis de interpretar |
| BERTScore uma resposta por vez | `BertScore.avaliar_pergunta` | Lento; dá para calcular em lote |
| Métricas com o Qwen na GPU | `generate_responses` | Disputa de VRAM entre o Qwen, o BERT e o Ollama |
| Métricas carregadas antes de checar arquivos | `generate_responses`, `llm_ada/avaliacao/eval.py:139-147` | Custo inútil se for parar por arquivo existente |
| Sem resumo | `generate_responses` | Não há médias nem taxa de vitória do QLoRA |
| Juiz sem temperatura nem seed | `ollama.chat` | Notas podem variar entre execuções |

## Documentação desatualizada

- O `README.md` diz que o eval usa 10 perguntas (`EVAL_QUESTION_LIMIT = 10`) e que "o script apenas gera e salva os textos, sem comparar as respostas". O código usa 300 e calcula métricas.
- O `README.md` diz que o treino "treina uma época". O `SFTConfig` usa `num_train_epochs=3`.
- O `README.md` cita um `requiriments.txt` que não existe.
- `docs/HPO.md` lista épocas 1, 2, 3; o código usa 1 a 5.
- `run_experiments.py` diz "padrão: 20" na ajuda de `--experiments`, mas `DEFAULT_EXPERIMENTS = 2`.

## Testes

- `test_limits_selection_to_ten_questions_after_previews` falha (`22 != 10`) desde o primeiro commit.
- Não há testes para `BertScore`, `LLMJudge` nem `--modelo`.

## Código morto ou sobrando

- O benchmark ainda lê e plota JSONs antigos de geração (`_save_generation_pngs`, `plot_decode_curves`, `plot_run_comparison_bars`, `plot_throughput_memory`, `plot_prefill_vs_decode_scatter` em `llm_ada/benchmark/benchmark_plots.py`, e o ramo `else` de `render_run`). Nenhum código atual produz esse formato.
- Comentários `# <-- NOVO IMPORT` e `# <-- NOVAS COLUNAS ABAIXO` em `llm_ada/avaliacao/eval.py`.

## Maiores arquivos

`llm_ada/avaliacao/eval.py` (335), `llm_ada/benchmark/benchmark.py` (294) e `llm_ada/hpo/optuna.py` (264). O `eval.py` é o que mais mudou e mistura geração e métricas no mesmo laço; separar as duas etapas foi proposto e está guardado em `eval-duas-etapas.patch`, fora do repositório.
