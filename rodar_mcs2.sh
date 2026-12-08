#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate

if [ ! -f saida/baseline-mcs2/adapter_config.json ]; then
    python finetune_baseline.py --dataset dataset/multiclinsum2.xlsx --nome baseline-mcs2 --max-length 2048 2>&1 | tee -a logs/baseline-mcs2.log
else
    echo "baseline-mcs2 já concluído; pulando finetune" | tee -a logs/baseline-mcs2.log
fi
python hpo_frameworks.py --dataset dataset/multiclinsum2.xlsx --nome cmp-mcs2 --max-length 2048 2>&1 | tee -a logs/cmp-mcs2.log
