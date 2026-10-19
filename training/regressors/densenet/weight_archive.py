"""Atomic, self-describing archives of all chains' sampled parameter arrays."""
from collections.abc import Mapping
import json
import os
from pathlib import Path

import numpy as np


def flatten_weights(position, prefix=''):
    result = {}
    for key, value in position.items():
        name = prefix+str(key)
        if isinstance(value, Mapping):
            result.update(flatten_weights(value, name+'/'))
        else:
            result[name] = np.asarray(value)
    return result


def save_weights(path, position, *, step, covariance):
    path = Path(path)
    arrays = flatten_weights(position)
    chains = next(iter(arrays.values())).shape[0]
    if any(a.shape[0] != chains or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('Invalid sampled weights')
    metadata = {'version': 1, 'step': int(step), 'chains': chains, 'covariance': covariance,
                'parameters': {k: {'shape': list(v.shape), 'dtype': str(v.dtype)} for k, v in arrays.items()}}
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream, __metadata__=json.dumps(metadata), **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def load_weights(path):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data['__metadata__']))
        if metadata['version'] != 1 or set(data.files)-{'__metadata__'} != set(metadata['parameters']):
            raise ValueError('Invalid sampled-weight archive schema')
        tree = {}
        for name, spec in metadata['parameters'].items():
            value = data[name]
            if list(value.shape) != spec['shape'] or str(value.dtype) != spec['dtype']:
                raise ValueError('Sampled-weight shape or dtype mismatch')
            node = tree
            parts = name.split('/')
            for key in parts[:-1]:
                node = node.setdefault(key, {})
            node[parts[-1]] = value
    return tree, metadata


def save_training_weights(path, model, evaluation_model, *, epoch, evaluation_uses_ema):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    torch.save({'epoch': epoch,
                'model': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'evaluation_model': {k: v.detach().cpu() for k, v in evaluation_model.state_dict().items()},
                'evaluation_uses_ema': evaluation_uses_ema}, tmp)
    os.replace(tmp, path)
