#!/usr/bin/env python3
"""Run a bounded study using the existing optuna.py and select its best trial.

python -m ada_llm.experiments.run_experiments --experiments 20 --dry-run
python -m ada_llm.experiments.run_experiments --experiments 20
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re

from ada_llm.paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
DEFAULT_EXPERIMENTS = 2
DEFAULT_STUDY = 'qwen35-4b-experiments'


def load_hpo():
    """Load the existing script without shadowing the installed Optuna package."""
    spec = importlib.util.spec_from_file_location('ada_hpo_batch_entry', ROOT / 'src' / 'ada_llm' / 'hpo' / 'optuna.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def existing_study(optuna, output: Path, name: str):
    database = output / 'optuna.db'
    if not database.is_file():
        return None
    try:
        return optuna.load_study(study_name=name, storage=f'sqlite:///{database}')
    except KeyError:
        # The database can contain other studies without this one existing yet.
        return None


def save_best_trial(hpo, optuna, output: Path, name: str) -> dict | None:
    study = existing_study(optuna, output, name)
    completed = [] if study is None else [
        t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        print('Nenhum trial concluído: não há best trial. Confira worker.log em cada trial.')
        return None
    best = study.best_trial
    trial_dir = Path(best.user_attrs['output_dir'])
    config_path = trial_dir / 'trial_config.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    winner = {
        'study_name': name, 'trial': best.number,
        'objective': 'final_eval_loss', 'direction': 'minimize',
        'final_eval_loss': best.value,
        'params': config['params'], 'sampled_params': best.params,
        'seed': config['seed'], 'adapter_dir': str(trial_dir / 'adapter'),
        'trial_dir': str(trial_dir), 'full_config': str(config_path),
        'mlflow_run_id': best.user_attrs['mlflow_run_id'],
    }
    winner_path = output / name / 'best_trial.json'
    hpo.write_json(winner_path, winner)
    print(f"\nBest trial: {best.number} | eval_loss: {best.value:.6f}")
    print('Hiperparâmetros da execução:')
    print(json.dumps(winner['params'], ensure_ascii=False, indent=2))
    print(f"Adaptador treinado: {winner['adapter_dir']}")
    print(f'Resumo: {winner_path}')
    return winner


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiments', type=int, default=DEFAULT_EXPERIMENTS,
                        help='Limite TOTAL do estudo, incluindo falhas (padrão: 20).')
    parser.add_argument('--study-name', default=DEFAULT_STUDY)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'saida' / 'hpo')
    parser.add_argument('--seed', type=int, default=8565324)
    parser.add_argument('--extended', action='store_true',
                        help='Também varia weight_decay e lr_scheduler_type.')
    parser.add_argument('--dry-run', action='store_true',
                        help='Mostra o plano sem treinar, consultar banco ou criar arquivos.')
    args = parser.parse_args(argv)
    if args.experiments < 1:
        parser.error('experiments deve ser um inteiro positivo.')
    if not 0 <= args.seed < 2**32:
        parser.error('seed deve estar entre 0 e 2**32 - 1.')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.study_name):
        parser.error('study-name deve conter apenas letras, números, hífen e sublinhado.')
    hpo = load_hpo()
    output = args.output_dir.resolve()
    spec = hpo.experiment_spec(args.seed, False, args.extended)
    if args.dry_run:
        print(json.dumps({
            'study_name': args.study_name, 'max_total_experiments': args.experiments,
            'output_dir': str(output / args.study_name), 'study': spec,
            'new_experiments': 'Calculado ao executar, descontando tentativas existentes.',
            'selection': 'Menor final_eval_loss entre trials COMPLETE.',
        }, ensure_ascii=False, indent=2))
        return
    signature = output / args.study_name / 'study_config.json'
    if signature.is_file() and json.loads(signature.read_text(encoding='utf-8')) != spec:
        raise ValueError('Dados, código, seed ou espaço de busca mudaram. Use outro --study-name.')
    optuna = hpo.import_optuna()
    study = existing_study(optuna, output, args.study_name)
    # Queued trials have not consumed an attempt yet. In-flight attempts do count.
    attempted = 0 if study is None else sum(
        t.state != optuna.trial.TrialState.WAITING for t in study.trials)
    remaining = max(0, args.experiments - attempted)
    print(f'Estudo {args.study_name}: limite total={args.experiments}; '
          f'tentativas existentes={attempted}; novas={remaining}.')
    if remaining:
        command = ['--n-trials', str(remaining), '--study-name', args.study_name,
                   '--output-dir', str(output), '--seed', str(args.seed)]
        if args.extended:
            command.append('--extended')
        hpo.main(command)
    else:
        print('Limite já atingido. Selecionando o best trial sem treinar novamente.')
    if save_best_trial(hpo, optuna, output, args.study_name) is None:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
