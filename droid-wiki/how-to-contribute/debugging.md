# Depuração

## Erros comuns

| Mensagem | Causa | O que fazer |
|---|---|---|
| `ModuleNotFoundError: No module named 'bert_score'` ou `'ollama'` | Não estão no `requirements.txt` | `pip install bert-score ollama` |
| `ModuleNotFoundError: No module named 'llm_ada'` | Comando rodado fora da raiz ou com `python arquivo.py` | Rode `python -m llm_ada....` da raiz do repositório |
| `Este treino requer uma GPU NVIDIA com CUDA.` / `A inferência requer...` | Sem CUDA | Use uma máquina com GPU NVIDIA |
| `Esta configuração requer uma GPU com suporte a BF16.` | GPU antiga | GPU Ampere ou mais nova |
| `A primeira aba deve conter as colunas 'question' e 'answer'.` | Cabeçalho da planilha | Corrija os nomes, em minúsculas |
| `FileNotFoundError: .../seed.txt` | Pasta em `--modelo` sem treino | Passe uma pasta gerada pelo treino |
| `As prévias não correspondem à divisão recuperada...` | Dataset ou `EVAL_RATIO` mudou desde o treino | Volte o dataset e `EVAL_RATIO` aos do treino |
| `O resultado já existe: ...` | Avaliação já rodou nessa pasta | Mova os `eval_*` para outro lugar |
| `Dados, código, seed ou espaço de busca mudaram. Use outro --study-name.` | Assinatura do HPO mudou | Use outro `--study-name` |
| `Trial N falhou. Consulte .../worker.log` | Erro dentro do worker do HPO | Leia o `worker.log` do trial |

## Notas do juiz iguais a 0

Abra a coluna `llm_justificativa_*`. Se começar com `Erro na chamada do Ollama:`, o problema é o Ollama, não a resposta. Confira:

```bash
ollama list                 # atla/selene-mini aparece?
ollama run atla/selene-mini "teste"
curl http://localhost:11434/api/tags
```

## Onde olhar

- **Terminal:** o treino imprime seed, tamanhos da divisão e as prévias; a avaliação imprime seed, número de prévias e um progresso por resposta.
- **Benchmark:** `<pasta>/benchmarks/<modo>_*/report.txt` mostra `status` e `error` de execuções que falharam.
- **Arquivos parciais:** a avaliação grava linha a linha. Se parou na rodada 2, `eval_base_predictions.jsonl` está completo.
- **HPO:** `saida/hpo/<estudo>/trial_NNNN/worker.log` e a interface do MLflow (`docs/MLFLOW_GUIDE.md`).
