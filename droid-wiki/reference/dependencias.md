# Dependências

## Python

| Pacote | Versão | Arquivo | Usado em |
|---|---|---|---|
| torch, torchvision | conforme a CUDA | instalação manual | tudo que usa GPU |
| unsloth, unsloth_zoo | sem limite | `requirements.txt` | `llm_ada/modelo/qwen_core.py`, carregamento no eval |
| transformers | `>=5.2.0,<6` | `requirements.txt` | `set_seed`, chat template |
| trl | `>=0.24.0,<1` | `requirements.txt` | `SFTTrainer`, `SFTConfig` |
| datasets | `>=4.3.0,<5` | `requirements.txt` | `load_data` |
| accelerate, peft, bitsandbytes, sentencepiece, pillow | sem limite | `requirements.txt` | dependências do Unsloth e da quantização |
| openpyxl | `>=3.1,<4` | `requirements.txt` | `read_examples` |
| matplotlib | `>=3.8,<4` | `requirements.txt` | `llm_ada/benchmark/benchmark_plots.py` |
| bert-score | sem limite | **não listado** | `BertScore` no eval |
| ollama | sem limite | **não listado** | `LLMJudge` no eval |
| optuna | `>=4.3,<6` | `requirements-hpo.txt` | HPO |
| mlflow | `>=3,<4` | `requirements-hpo.txt` | HPO |
| plotly | `>=5.24,<7` | `requirements-hpo.txt` | gráficos do Optuna |
| scikit-learn | `>=1.5,<2` | `requirements-hpo.txt` | importância fANOVA |

## Modelos e serviços

| Recurso | Origem | Usado em |
|---|---|---|
| `unsloth/Qwen3.5-4B` | Hugging Face | treino, HPO e base da avaliação |
| `bert-base-multilingual-cased` | Hugging Face, via `bert-score` com `lang='pt'` | BERTScore |
| `atla/selene-mini` | Ollama (`ollama pull atla/selene-mini`), servidor local | juiz |
