"""Small MLflow helpers; Trainer itself logs training parameters and loss curves.

Imports MLflow lazily so --dry-run does not need tracking dependencies and
Unsloth can still be imported before torch/transformers.
"""
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
import json
import os
from pathlib import Path


def configure_tracking(output: Path, experiment_name: str, tracking_uri=None):
    """Configure the local SQLite store and artifact directory (or a supplied URI)."""
    import mlflow
    uri = tracking_uri or f"sqlite:///{output / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    experiment_id = (experiment.experiment_id if experiment is not None else
                     mlflow.create_experiment(experiment_name,
                                              artifact_location=(output / 'mlartifacts').as_uri()))
    return uri, mlflow.set_experiment(experiment_id=experiment_id)


@contextmanager
def trial_run(config, train_count, eval_count):
    """Attach the worker to the child run already created by the controller."""
    import mlflow
    # Prevent Trainer's callback from creating another run or uploading checkpoints.
    for name in ('MLFLOW_RUN_ID', 'MLFLOW_NESTED_RUN', 'MLFLOW_EXPERIMENT_NAME'):
        os.environ.pop(name, None)
    os.environ['HF_MLFLOW_LOG_ARTIFACTS'] = 'FALSE'
    mlflow.set_tracking_uri(config['tracking_uri'])
    with mlflow.start_run(run_id=config['run_id']):
        mlflow.log_dict(config, 'trial_config.json')
        mlflow.log_params({'train_examples': train_count, 'validation_examples': eval_count})
        yield


def log_trial_setup(args, model):
    """Save full snapshots; report_to='mlflow' handles parameters and curves."""
    import mlflow

    def log_params_resilient(params):
        try:
            mlflow.log_params(params)
            return
        except Exception as error:
            if "Changing param values is not allowed" not in str(error):
                raise
        for key, value in params.items():
            try:
                mlflow.log_param(key, value)
            except Exception as error:
                if "Changing param values is not allowed" not in str(error):
                    raise
                mlflow.set_tag(f"current_{key}", str(value))
                print(f"Aviso: param MLflow {key} já existia; valor atual registrado como tag.")

    def safe_version(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    lora = json.loads(json.dumps(model.peft_config['default'].to_dict(),
                                default=lambda v: sorted(v) if isinstance(v, set) else str(v)))
    kernel_flags = {
        'unsloth_forced_float32': os.environ.get('UNSLOTH_FORCE_FLOAT32', '0'),
        'xformers_available': str(find_spec('xformers') is not None).lower(),
        'causal_conv1d_available': str(find_spec('causal_conv1d') is not None).lower(),
        'mslk_available': str(find_spec('mslk') is not None).lower(),
    }
    log_params_resilient(kernel_flags)
    snapshots = {
        'sft_config': args.to_dict(), 'lora_config': lora, 'kernel_flags': kernel_flags,
        'versions': {name: safe_version(name) for name in
                     ('torch', 'transformers', 'trl', 'unsloth', 'peft', 'optuna', 'mlflow',
                      'xformers', 'mslk', 'causal-conv1d')},
    }
    for name, data in snapshots.items():
        mlflow.log_dict(data, f'{name}.json')


def log_trial_results(metrics, output: Path, trainer, tokenizer, *, package_model=False):
    """Log final metrics and existing local artifacts without copying base weights."""
    import mlflow
    if trainer is not None:
        mlflow.log_metrics(metrics, step=trainer.state.global_step)
    else:
        mlflow.log_metrics(metrics)
    for name in ('history.json', 'result.json', 'val_respostas.json', 'train_results.json',
                 'treino_resumo.json', 'trial_config.json', 'seed.txt'):
        path = output / name
        if path.is_file():
            mlflow.log_artifact(str(path))
    mlflow.log_artifacts(str(output / 'adapter'), artifact_path='adapter')
    if package_model:
        try:
            mlflow.transformers.log_model(
                transformers_model={'model': trainer.model, 'tokenizer': tokenizer},
                task='text-generation', name='model',
            )
        except Exception as error:
            mlflow.set_tag('transformers_model_packaging_error', str(error)[:1000])
            print(f'Aviso: adaptador salvo; empacotamento MLflow falhou: {error}')
