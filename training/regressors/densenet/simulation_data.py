"""Shared simulation selection for CNN training, conversion and sampling."""
import json
import os
from pathlib import Path


BASE = Path('/pscratch/sd/d/dkn16/fair_universe_wl')
DATASETS = {
    'phase1': dict(dir=str(BASE / 'phase1'),
                   kappa='WIDE12H_bin2_2arcmin_kappa.npy', label='label.npy'),
    'phase2': dict(dir=os.environ.get('WL_DATA', str(BASE / 'public_data')),   # WL_DATA: the challenge's public data
                   kappa='WIDE12H_bin2_2arcmin_kappa_newrealization.npy',
                   label='label_newrealization.npy'),
}


def warm_start_dataset(warm_dirs, train_set, covariance):
    """Reject accidentally mixing training simulations or covariance heads."""
    expected_loss = {'diagonal': 'gauss', 'full': 'gauss_full'}[covariance]
    for directory in warm_dirs:
        config = json.loads((Path(directory) / 'args.json').read_text())
        if config.get('train_set', 'phase2') != train_set:
            raise ValueError(f'Training dataset mismatch for {directory}: requested {train_set}')
        if config.get('loss', 'gauss') != expected_loss:
            raise ValueError(f'Covariance head mismatch for {directory}: requested {covariance}')
    return DATASETS[train_set]
