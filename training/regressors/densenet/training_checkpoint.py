"""Atomic training outputs; the resume checkpoint owns the committed selection."""
from pathlib import Path

import torch

from evaluate_saved_weights import atomic_npz
from run_architecture_sweep import write_json


def atomic_torch_save(value, path):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    torch.save(value, temp)
    temp.replace(path)


def publish_selected(directory, selected):
    """Export the selected weights/metrics/predictions from one committed bundle."""
    directory = Path(directory)
    atomic_torch_save(selected['model'], directory/'best_model.pt')
    write_json(directory/'best_metrics.json', selected['metrics'])
    for filename, values in selected['predictions'].items():
        atomic_npz(directory/filename, **values)


def restore_committed_outputs(directory, checkpoint):
    # A signal can arrive between best-weight export and the last-checkpoint
    # rename. Repair exports from the authoritative last completed epoch.
    directory = Path(directory)
    write_json(directory/'history.json', checkpoint['history'])
    if checkpoint.get('selected') is not None:
        publish_selected(directory, checkpoint['selected'])
