#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -x .venv/bin/python ]; then .venv/bin/python -c "import ada_llm" 2>/dev/null || .venv/bin/python -m pip install -e . --no-deps; fi

mkdir -p resultados_mcs2/baseline-mcs2 resultados_mcs2/cmp-mcs2 resultados_mcs2/logs resultados_mcs2/dataset

sync_once() {
    if [ -f saida/baseline-mcs2/adapter_config.json ] && [ ! -f resultados_mcs2/.baseline_mlflow_complemento.done ] && ! pgrep -f 'finetune_baseline.*baseline-mcs2' >/dev/null; then
        .venv/bin/python -m ada_llm.ops.complementar_mlflow_baseline >> logs/complemento-mlflow-baseline.log 2>&1 && touch resultados_mcs2/.baseline_mlflow_complemento.done || true
    fi
    [ ! -d saida/baseline-mcs2 ] || rsync -a --exclude 'checkpoint-*/' saida/baseline-mcs2/ resultados_mcs2/baseline-mcs2/ 2>/dev/null || true
    [ ! -d saida/cmp-mcs2 ] || rsync -a --exclude 'checkpoint-*/' saida/cmp-mcs2/ resultados_mcs2/cmp-mcs2/ 2>/dev/null || true
    [ ! -d logs ] || rsync -a logs/ resultados_mcs2/logs/ 2>/dev/null || true
    [ ! -f dataset/multiclinsum2.xlsx ] || cp -u dataset/multiclinsum2.xlsx resultados_mcs2/dataset/ 2>/dev/null || true
    [ ! -f dataset/multiclinsum2_test_set_with_summaries.zip ] || cp -u dataset/multiclinsum2_test_set_with_summaries.zip resultados_mcs2/dataset/ 2>/dev/null || true
}

if [ "${1:-}" = "--once" ]; then
    sync_once
    exit 0
fi

while true; do
    sync_once
    sleep 60
done
