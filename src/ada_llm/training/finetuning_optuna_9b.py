#!/usr/bin/env python3
"""Optuna + fine-tuning do Qwen3.5 9B, isolado (sem o 4B), num comando sÃ³.

Etapas:
  1. Confere a VRAM livre (mesmo GpuGuard do finetune_9b.py).
  2. Busca com Optuna sÃ³ no 9B, reaproveitando o optuna.py (mesmo espaÃ§o de busca,
     um processo por trial, MLflow, CSV, grÃ¡ficos e importÃ¢ncias).
  3. Re-treina a melhor configuraÃ§Ã£o com o finetune_9b.py, uma vez por seed, e grava
     adaptadores que o eval.py lÃª (--modelo-dir).
  4. Gera resumo.json comparando a loss da busca com a loss de cada seed.

Uso:
    python finetuning_optuna_9b.py --dry-run
    python finetuning_optuna_9b.py --n-trials 12 --final-seeds 42,43,44
    python finetuning_optuna_9b.py --skip-search --final-seeds 42   # sÃ³ re-treina o melhor salvo
    python finetuning_optuna_9b.py --skip-final                      # sÃ³ a busca
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

from ada_llm.paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
MODEL_ID = "unsloth/Qwen3.5-9B"
STUDY_NAME = "qwen35-9b-isolado"
OUTPUT = ROOT / "saida" / "hpo-9b"
FINAL_OUTPUT = ROOT / "saida" / "qwen35-9b-optuna"
# ParÃ¢metros do Optuna que o finetune_9b.py aceita, com o nome do argumento da CLI.
PARAM_FLAGS = {"num_train_epochs": "--epochs", "learning_rate": "--learning-rate",
               "warmup_ratio": "--warmup-ratio", "lr_scheduler_type": "--lr-scheduler-type",
               "weight_decay": "--weight-decay"}
# PadrÃµes do optuna.py quando a busca nÃ£o varia scheduler/weight_decay.
SEARCH_DEFAULTS = {"lr_scheduler_type": "linear", "weight_decay": 0.0}


def load_hpo_module():
    """Carrega o optuna.py do repo com outro nome, para nÃ£o esconder o pacote optuna."""
    spec = importlib.util.spec_from_file_location("ada_optuna_hpo", ROOT / "src" / "ada_llm" / "hpo" / "optuna.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_vram(min_free: float) -> None:
    """Roda o GpuGuard num processo Ã  parte: o processo principal nÃ£o cria contexto CUDA."""
    code = ("import ada_llm.training.finetune_9b as ft, sys; "
            f"ft.GpuGuard({float(min_free)!r}).check()")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=False)
    if result.returncode:
        raise SystemExit("VRAM insuficiente ou GPU indisponÃ­vel; nada foi treinado.")


def search_argv(args) -> list[str]:
    argv = ["--model-id", args.model_id, "--study-name", args.study_name,
            "--output-dir", str(args.output_dir), "--n-trials", str(args.n_trials),
            "--seed", str(args.seed), "--experiment-name", args.experiment_name]
    if args.extended:
        argv.append("--extended")
    if args.tracking_uri:
        argv += ["--tracking-uri", args.tracking_uri]
    return argv


def best_params(study_dir: Path) -> dict:
    path = study_dir / "best_params.json"
    if not path.exists():
        raise SystemExit(f"NÃ£o achei {path}. Rode a busca antes (sem --skip-search).")
    return json.loads(path.read_text(encoding="utf-8"))


def finetune_argv(params: dict, seed: int, output_dir: Path, args) -> list[str]:
    merged = {**SEARCH_DEFAULTS, **params}
    argv = [sys.executable, "-m", "ada_llm.training.finetune_9b", "--model-id", args.model_id,
            "--seed", str(seed), "--output-dir", str(output_dir),
            "--min-free-vram", str(args.min_free_vram)]
    for name, flag in PARAM_FLAGS.items():
        if name in merged:
            argv += [flag, str(merged[name])]
    return argv


def read_eval_loss(output_dir: Path):
    path = output_dir / "eval_results.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("eval_loss")


def summarize(best: dict, runs: list[dict]) -> dict:
    losses = [r["eval_loss"] for r in runs if r["eval_loss"] is not None]
    return {
        "model_id": MODEL_ID if not runs else runs[0].get("model_id", MODEL_ID),
        "busca": {"trial": best["trial"], "final_eval_loss": best["final_eval_loss"], "params": best["params"]},
        "final": runs,
        "final_media": statistics.fmean(losses) if losses else None,
        "final_desvio": statistics.stdev(losses) if len(losses) > 1 else None,
        "nota": "Loss de validaÃ§Ã£o, nÃ£o qualidade. Avalie cada adaptador com eval.py --modelo-dir.",
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--study-name", default=STUDY_NAME)
    p.add_argument("--output-dir", type=Path, default=OUTPUT)
    p.add_argument("--final-dir", type=Path, default=FINAL_OUTPUT)
    p.add_argument("--n-trials", type=int, default=12)
    p.add_argument("--seed", type=int, default=42, help="Seed da busca.")
    p.add_argument("--final-seeds", default="42", help="Seeds do re-treino final, separadas por vÃ­rgula.")
    p.add_argument("--extended", action="store_true", help="TambÃ©m varia weight_decay e scheduler.")
    p.add_argument("--experiment-name", default="ada-qlora-optuna-9b")
    p.add_argument("--tracking-uri")
    p.add_argument("--min-free-vram", type=float, default=12.0)
    p.add_argument("--gpu", help="Ãndice da GPU (CUDA_VISIBLE_DEVICES).")
    p.add_argument("--skip-search", action="store_true")
    p.add_argument("--skip-final", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    try:
        args.final_seeds = [int(s) for s in args.final_seeds.split(",") if s.strip()]
    except ValueError:
        p.error("--final-seeds deve ser uma lista de inteiros, ex.: 42,43,44")
    if not args.final_seeds and not args.skip_final:
        p.error("Informe ao menos uma seed em --final-seeds.")
    args.output_dir, args.final_dir = args.output_dir.resolve(), args.final_dir.resolve()
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu  # herdado pelos subprocessos
    study_dir = args.output_dir / args.study_name
    hpo = load_hpo_module()

    if args.dry_run:
        print("== Busca ==")
        hpo.main(search_argv(args) + ["--dry-run"])
        print("== Re-treino final ==")
        for seed in args.final_seeds:
            print(" ".join(finetune_argv({"<melhores>": "do best_params.json"}, seed,
                                         args.final_dir / f"seed-{seed}", args)))
        return

    if not args.skip_search:
        check_vram(args.min_free_vram)
        hpo.main(search_argv(args))
    if args.skip_final:
        return

    best = best_params(study_dir)
    print(f"Melhor trial {best['trial']}: loss {best['final_eval_loss']}, {best['params']}")
    runs = []
    for seed in args.final_seeds:
        out = args.final_dir / f"seed-{seed}"
        if (out / "adapter_config.json").exists():
            print(f"Seed {seed}: adaptador jÃ¡ existe em {out}; reaproveitando.")
        else:
            result = subprocess.run(finetune_argv(best["params"], seed, out, args), cwd=ROOT, check=False)
            if result.returncode:
                print(f"Seed {seed} falhou (cÃ³digo {result.returncode}); seguindo para a prÃ³xima.")
        runs.append({"seed": seed, "output_dir": str(out), "eval_loss": read_eval_loss(out),
                     "model_id": args.model_id})

    summary = summarize(best, runs)
    args.final_dir.mkdir(parents=True, exist_ok=True)
    path = args.final_dir / "resumo.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Resumo em {path}")
    for run in runs:
        print(f"  python -m ada_llm.evaluation.eval --modelo-dir {run['output_dir']}")


if __name__ == "__main__":
    main()
