"""Small MLflow helpers; Trainer itself logs training parameters and loss curves.

Imports MLflow lazily so --dry-run does not need tracking dependencies and
Unsloth can still be imported before torch/transformers.
"""
from contextlib import contextmanager
from importlib.metadata import version
import json
import os
from pathlib import Path


def configure_tracking(output: Path, experiment_name: str, tracking_uri=None):
    """Configure the local SQLite store and artifact directory (or a supplied URI)."""
    import mlflow
    # No Windows o Path renderiza barras invertidas, e o MLflow só aceita o
    # caminho do SQLite com barras normais (sqlite:///C:/...).
    uri = tracking_uri or f"sqlite:///{output.as_posix()}/mlflow.db"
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
    lora = json.loads(json.dumps(model.peft_config['default'].to_dict(),
                                default=lambda v: sorted(v) if isinstance(v, set) else str(v)))
    snapshots = {
        'sft_config': args.to_dict(), 'lora_config': lora,
        'versions': {name: version(name) for name in
                     ('torch', 'transformers', 'trl', 'unsloth', 'peft', 'optuna', 'mlflow')},
    }
    for name, data in snapshots.items():
        mlflow.log_dict(data, f'{name}.json')


def log_trial_results(metrics, output: Path, trainer, tokenizer, *, package_model=False):
    """Log final metrics and existing local artifacts without copying base weights."""
    import mlflow
    mlflow.log_metrics(metrics, step=trainer.state.global_step)
    for name in ('history.json', 'result.json'):
        mlflow.log_artifact(str(output / name))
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
