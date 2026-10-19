"""
Datasets of 88x88 blocks cut from the Phase-2 convergence maps.

TrainBlocks: random map from the training split, random crop origin (>= 60% observed
pixels), fresh shape noise, random flips of block+mask together.
ValBlocks:   the fixed 17-block grid on a fixed subset of held-out maps, with a fixed
noise seed per block, so validation numbers are comparable across checkpoints.
Both return (x, mask, y) with x, mask of shape (1, 88, 88) and y the standardized
(Omega_m, S_8) of the map (ignored by the unconditional model).
"""

import numpy as np
import torch
from torch.utils.data import Dataset

from fm_common import BLOCK_H, BLOCK_W, NOISE_SIGMA, MAP_STD, fixed_block_grid, crop_positions
NOISE = NOISE_SIGMA        # shape-noise level added to the blocks; train_fm.py --noise_sigma 0 trains on the noiseless signal (8 Oct)


def flip_pair(x, m, rng):
    if rng.random() < 0.5:
        x, m = x[::-1], m[::-1]
    if rng.random() < 0.5:
        x, m = x[:, ::-1], m[:, ::-1]
    return np.ascontiguousarray(x), np.ascontiguousarray(m)


class TrainBlocks(Dataset):
    def __init__(self, kappa, labels_std, mask, length, flip=True, min_valid=0.6):
        self.kappa = kappa                      # (N, 1424, 176) float16 noiseless
        self.labels = labels_std.astype(np.float32)   # (N, 2)
        self.mask = mask.astype(np.float32)
        self.pos = crop_positions(mask, (BLOCK_H, BLOCK_W), stride=4, min_valid=min_valid)
        self.length = length
        self.flip = flip

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng()           # numpy is seeded per worker by torch
        n = rng.integers(len(self.kappa))
        r, c = self.pos[rng.integers(len(self.pos))]
        blk = self.kappa[n, r:r + BLOCK_H, c:c + BLOCK_W].astype(np.float32)
        mb = self.mask[r:r + BLOCK_H, c:c + BLOCK_W]
        x = (blk + NOISE * rng.standard_normal(blk.shape, dtype=np.float32) * mb) / MAP_STD
        if self.flip:
            x, mb = flip_pair(x, mb, rng)
        return torch.from_numpy(x[None]), torch.from_numpy(mb[None].copy()), torch.from_numpy(self.labels[n])


class ValBlocks(Dataset):
    def __init__(self, kappa, labels_std, mask, map_ids, seed=12345):
        self.kappa, self.labels = kappa, labels_std.astype(np.float32)
        self.mask = mask.astype(np.float32)
        self.grid = fixed_block_grid()
        self.items = [(n, g) for n in map_ids for g in range(len(self.grid))]
        self.seed = seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        n, g = self.items[i]
        r, c = self.grid[g]
        rng = np.random.default_rng(self.seed + i)
        blk = self.kappa[n, r:r + BLOCK_H, c:c + BLOCK_W].astype(np.float32)
        mb = self.mask[r:r + BLOCK_H, c:c + BLOCK_W]
        x = (blk + NOISE * rng.standard_normal(blk.shape, dtype=np.float32) * mb) / MAP_STD
        return torch.from_numpy(x[None]), torch.from_numpy(mb[None].copy()), torch.from_numpy(self.labels[n])
