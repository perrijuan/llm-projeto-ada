#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
python -c "import ada_llm" 2>/dev/null || python -m pip install -e . --no-deps

if [ ! -f saida/baseline-mcs2/comparisons.json ]; then
    python -m ada_llm.training.finetune_baseline --dataset dataset/multiclinsum2.xlsx --nome baseline-mcs2 --max-length 2048 2>&1 | tee -a logs/baseline-mcs2.log
else
    echo "baseline-mcs2 já concluído; pulando finetune" | tee -a logs/baseline-mcs2.log
fi
python -m ada_llm.hpo.hpo_frameworks --dataset dataset/multiclinsum2.xlsx --nome cmp-mcs2 --max-length 2048 2>&1 | tee -a logs/cmp-mcs2.log
