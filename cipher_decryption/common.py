import os
import random
import re
import shlex
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path):
    with Path(path).open(encoding='utf-8') as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError('Configuration must be a YAML mapping')
    return config


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_environment(path='.env'):
    path = Path(path)
    if path.is_file():
        for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if line.startswith('export '):
                line = line[7:].lstrip()
            key, separator, value = line.partition('=')
            key = key.strip()
            if not separator or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key):
                raise ValueError(f'Invalid environment assignment on line {number}')
            try:
                parsed = shlex.split(value.strip(), comments=True, posix=True)
            except ValueError:
                raise ValueError(f'Invalid environment quoting on line {number}') from None
            os.environ.setdefault(key, ' '.join(parsed))
    for alias, canonical in [('HUGGINGFACE_KEY', 'HF_TOKEN'), ('WANDB_KEY', 'WANDB_API_KEY')]:
        if os.environ.get(alias):
            os.environ.setdefault(canonical, os.environ[alias])


def save_checkpoint(path, model, optimizer, epoch, config, vocabulary=None, **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model_state = model.state_dict()
    if optimizer is not None:
        optimizer_state = optimizer.state_dict()
    else:
        optimizer_state = None
    checkpoint = {
        'model_state_dict': model_state,
        'optimizer_state_dict': optimizer_state,
        'epoch': epoch,
        'config': config,
        'vocabulary': vocabulary,
    }
    if checkpoint.keys() & extra.keys():
        raise ValueError('Extra checkpoint fields cannot overwrite required fields')
    checkpoint.update(extra)
    descriptor, temporary_path = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    os.close(descriptor)
    try:
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)
    finally:
        Path(temporary_path).unlink(missing_ok=True)


def load_checkpoint(path, device):
    return torch.load(path, map_location=device, weights_only=True)


def download_checkpoint(repo_id, filename='checkpoint.pt', revision=None):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo_id, filename=filename, revision=revision, repo_type='model')


def upload_checkpoint(path, repo_id, filename='checkpoint.pt'):
    from huggingface_hub import HfApi

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if not repo_id:
        raise ValueError('A public Hugging Face repository ID is required')
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type='model', private=False, exist_ok=True)
    api.update_repo_settings(repo_id=repo_id, repo_type='model', private=False)
    commit = api.upload_file(path_or_fileobj=str(path), path_in_repo=filename, repo_id=repo_id, repo_type='model')
    info = api.model_info(repo_id=repo_id, revision=commit.oid)
    if info.private is not False:
        raise RuntimeError('Uploaded Hugging Face model repository is not public')
    return commit.oid


def start_wandb(config, run_name, log_directory):
    import wandb

    tracking = config.get('tracking', {})
    if not tracking.get('enabled', True) or tracking.get('mode') == 'disabled':
        return None
    if tracking.get('mode', 'online') != 'online':
        raise ValueError('Enabled training tracking requires W&B online mode')
    if wandb.run is not None:
        if wandb.run.settings.mode != 'online':
            raise RuntimeError('The active W&B run is not online')
        return wandb.run
    if not os.environ.get('WANDB_API_KEY') and not wandb.api.api_key:
        raise RuntimeError('W&B online tracking requires WANDB_API_KEY or saved authentication')
    if not tracking.get('wandb_project'):
        raise ValueError('tracking.wandb_project is required for online logging')
    Path(log_directory).mkdir(parents=True, exist_ok=True)
    run = wandb.init(project=tracking['wandb_project'], entity=tracking.get('entity'), name=run_name, config=config, dir=str(log_directory), mode='online')
    if run is None or run.settings.mode != 'online':
        if run is not None:
            run.finish(exit_code=1)
        raise RuntimeError('W&B did not initialize an online run')
    return run


def log_wandb(run, metrics, step):
    if run is not None:
        run.log(metrics, step=step)


def finish_wandb(run):
    if run is not None:
        if sys.exc_info()[0] is not None:
            exit_code = 1
        else:
            exit_code = 0
        run.finish(exit_code=exit_code)


def build_optimizer(model, training_config):
    name = training_config.get('optimizer') or 'AdamW'
    if name.lower() != 'adamw':
        raise ValueError(f'Unsupported optimizer: {name}')
    parameters = model.parameters()
    policy = training_config.get('weight_decay_policy', 'all')
    if policy not in ('all', 'matrix_except_embeddings'):
        raise ValueError(f'Unsupported weight decay policy: {policy}')
    if training_config.get('exclude_marked_weight_decay', False) or policy != 'all':
        embeddings = set()
        for module in model.modules():
            if isinstance(module, torch.nn.Embedding):
                for parameter in module.parameters(recurse=False):
                    embeddings.add(id(parameter))
        decay = []
        no_decay = []
        for parameter in model.parameters():
            if getattr(parameter, '_no_weight_decay', False) or (
                    policy == 'matrix_except_embeddings' and (parameter.ndim < 2 or id(parameter) in embeddings)):
                no_decay.append(parameter)
            else:
                decay.append(parameter)
        parameters = []
        if decay:
            parameters.append({'params': decay})
        if no_decay:
            parameters.append({'params': no_decay, 'weight_decay': 0.0})
    return torch.optim.AdamW(
        parameters,
        lr=training_config['learning_rate'],
        betas=tuple(training_config.get('optimizer_betas', (0.9, 0.999))),
        weight_decay=training_config.get('weight_decay', 0.01),
        eps=training_config.get('optimizer_epsilon', 1e-8),
    )
