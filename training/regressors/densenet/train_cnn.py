"""
FAIR Universe Weak Lensing Challenge (Phase 2) - Step 1:
CNN regression of cosmological parameters (Omega_m, S_8) from convergence maps.

- Training data: 101 cosmologies x 256 realizations of noiseless kappa maps (1424 x 176).
- HSC-like shape noise (ng=30 gal/arcmin^2, 2 arcmin pixels) is added on the fly
  (fresh noise every epoch for training = data augmentation; fixed seeds for val).
- Split: 80/20 over the 256 realization indices (all cosmologies appear in both,
  which is the intended setup for this parameter-grid dataset).
- Mask: maps are zero outside the survey mask, noise is only added inside it, and the
  mask is passed as a 2nd input channel.
- Optionally (--holdout_cosmo N) N whole cosmologies are held out as an unseen-cosmology
  test set; --n_params 5 also regresses the nuisance parameters (T_AGN, f0, dz).
- --train_set phase1|phase2 picks the simulation set; --xsim_eval additionally evaluates on
  the other phase's maps (held-out cosmologies, and seen cosmologies at the val realizations).
- Loss: --loss gauss = Gaussian NLL (predicts mean + sigma per parameter, matching the Phase-1
  score); --loss vmim = VMIM (Jeffrey, Alsing & Lanusse 2021): the head emits a summary t of
  dimension n_params and a Gaussian-mixture density q(theta|t) is fit jointly by maximizing
  E[log q]. R^2 (of the predictive mean) and mean log q(theta|x) are reported per epoch.
"""

import argparse
import copy
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from simulation_data import DATASETS
from training_checkpoint import atomic_torch_save, publish_selected, restore_committed_outputs

DATA_DIR = "/pscratch/sd/d/dkn16/fair_universe_wl/public_data"
KAPPA_FILE = "WIDE12H_bin2_2arcmin_kappa_newrealization.npy"
LABEL_FILE = "label_newrealization.npy"
MASK_FILE = "WIDE12H_bin2_2arcmin_mask.npy"

NCOSMO, NREAL = 101, 256
SHAPE = (1424, 176)
NG = 30.0            # galaxies / arcmin^2 (fixed by the challenge)
PIX_ARCMIN = 2.0
NOISE_SIGMA = float(0.4 / np.sqrt(2 * NG * PIX_ARCMIN**2))  # ~0.02582 per pixel (a Python float: under NumPy 2 an np.float64 would upcast the float32 maps)
PARAM_NAMES = ["Om", "S8", "T_AGN", "f0", "dz"]


def phase1_score(y_true, y_pred, y_sigma):
    """Organizers' Phase-1 score on (Omega_m, S_8): -mean(sum(res^2/sig^2 + log sig^2 + 1000 res^2))."""
    r2_ = (y_true[:, :2] - y_pred[:, :2]) ** 2
    s2 = y_sigma[:, :2] ** 2
    return float(-np.mean(np.sum(r2_ / s2 + np.log(s2) + 1000 * r2_, axis=1)))


def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - y_true.mean(axis=0)) ** 2, axis=0)
    return 1.0 - ss_res / ss_tot


def selection_value(name, r2, record):
    if name == 'r2': return float(np.mean(r2))
    if name == 'phase1_score': return record['val_p1score']
    if name == 'lppd': return record['val_lppd']
    raise ValueError(f'Unknown checkpoint selection metric: {name}')


class KappaDataset(Dataset):
    def __init__(self, kappa, labels_scaled, mask, map_std, train, seed_offset=0, flip=False):
        self.flip = flip                      # random H/V flips of map+mask together (train only)
        self.kappa = kappa                    # (N, H, W) float16, noiseless
        self.labels = labels_scaled           # (N, 2) float32, standardized
        self.mask = mask.astype(np.float32)   # (H, W)
        self.map_std = map_std
        self.train = train
        self.seed_offset = seed_offset

    def __len__(self):
        return len(self.kappa)

    def __getitem__(self, i):
        m = self.kappa[i].astype(np.float32)
        if self.train:
            noise = np.random.randn(*SHAPE).astype(np.float32)
        else:
            rng = np.random.default_rng(1_000_000 + self.seed_offset + i)
            noise = rng.standard_normal(SHAPE, dtype=np.float32)
        m = (m + NOISE_SIGMA * noise * self.mask) / self.map_std
        # channel 0: noisy normalized map (0 outside mask); channel 1: the mask itself,
        # so the net can tell "masked" from "kappa ~ 0"
        x = np.stack([m, self.mask])
        if self.flip and self.train:
            if np.random.rand() < 0.5:
                x = x[:, ::-1]
            if np.random.rand() < 0.5:
                x = x[:, :, ::-1]
            x = np.ascontiguousarray(x)
        return torch.from_numpy(x), torch.from_numpy(self.labels[i])


def make_norm(c, kind):
    if kind == "bn":
        return nn.BatchNorm2d(c)
    return nn.GroupNorm(min(32, c), c)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, norm="bn"):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = make_norm(cout, norm)
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False)
        self.bn2 = make_norm(cout, norm)
        self.act = nn.SiLU()
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                make_norm(cout, norm),
            )
        else:
            self.short = nn.Identity()

    def forward(self, x):
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.act(h + self.short(x))


class MDNHead(nn.Module):
    """Conditional Gaussian mixture q(theta | t) with a full (Cholesky) covariance per component.
    Used for the VMIM loss: the CNN summary t is trained jointly by maximizing E[log q(theta | t)]."""

    def __init__(self, d_in, d, K=8, hidden=128):
        super().__init__()
        self.d, self.K = d, K
        self.n_tri = d * (d + 1) // 2
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, K * (1 + d + self.n_tri)))
        idx = torch.tril_indices(d, d)
        self.register_buffer("row", idx[0])
        self.register_buffer("col", idx[1])

    def forward(self, t):
        out = self.net(t).view(t.shape[0], self.K, 1 + self.d + self.n_tri)
        logits, means, tri = out[..., 0], out[..., 1:1 + self.d], out[..., 1 + self.d:]
        L = out.new_zeros(t.shape[0], self.K, self.d, self.d)
        L[:, :, self.row, self.col] = tri
        diag = torch.diagonal(L, dim1=-2, dim2=-1)
        L = L - torch.diag_embed(diag) + torch.diag_embed(torch.exp(diag.clamp(-7, 5)))
        return logits, means, L


def mdn_log_prob(logits, means, L, y):
    diff = (y[:, None, :] - means).unsqueeze(-1)                          # (B,K,d,1)
    z = torch.linalg.solve_triangular(L, diff, upper=False).squeeze(-1)  # (B,K,d)
    logdet = torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)       # (B,K)
    log_comp = -0.5 * (z ** 2).sum(-1) - logdet - 0.5 * means.shape[-1] * math.log(2 * math.pi)
    return torch.logsumexp(torch.log_softmax(logits, -1) + log_comp, dim=-1)   # (B,)


def mdn_moments(logits, means, L):
    """mixture mean and marginal std per parameter (point estimate + error bar)"""
    pi = torch.softmax(logits, -1)
    var_k = torch.diagonal(L @ L.transpose(-1, -2), dim1=-2, dim2=-1)    # (B,K,d)
    mean = (pi[..., None] * means).sum(1)
    second = (pi[..., None] * (var_k + means ** 2)).sum(1)
    return mean, torch.sqrt((second - mean ** 2).clamp_min(1e-12))


class CosmoCNN(nn.Module):
    """ResNet-18-style network; head sees global mean + std pooling of features.
    loss="gauss": head outputs (mean, log sigma) per parameter (diagonal-Gaussian NLL).
    loss="vmim":  head outputs a summary t (dim summary_dim) fed to an MDN q(theta | t)."""

    def __init__(self, n_params=2, width=64, in_ch=2, norm="bn", loss="gauss",
                 summary_dim=None, mdn_k=8):
        super().__init__()
        self.loss = loss
        n_tri = n_params * (n_params + 1) // 2
        d_out = {"gauss": 2 * n_params, "gauss_full": n_params + n_tri}.get(loss, summary_dim or n_params)
        if loss == "gauss_full":
            idx = torch.tril_indices(n_params, n_params)
            self.register_buffer("tri_row", idx[0])
            self.register_buffer("tri_col", idx[1])
        w = width
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, w, 5, stride=2, padding=2, bias=False),
            make_norm(w, norm),
            nn.SiLU(),
        )
        # 1424x176 -> 712x88 -> 356x44 -> 178x22 -> 89x11 -> 45x6
        stages = []
        chans = [w, w, 2 * w, 4 * w, 8 * w]
        for i in range(4):
            stages += [ResBlock(chans[i], chans[i + 1], stride=2, norm=norm),
                       ResBlock(chans[i + 1], chans[i + 1], norm=norm)]
        self.stages = nn.Sequential(*stages)
        self.head = nn.Sequential(
            nn.Linear(2 * chans[-1], 512),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 128),
            nn.SiLU(),
            nn.Linear(128, d_out),
        )
        self.n_params = n_params
        self.mdn = MDNHead(d_out, n_params, K=mdn_k) if loss == "vmim" else None

    def forward(self, x):
        f = self.stages(self.stem(x))               # (B, C, h, w)
        if getattr(self, 'pool_fp32', False):
            f = f.float()
        mu = f.mean(dim=(2, 3))
        sd = f.std(dim=(2, 3))
        out = self.head(torch.cat([mu, sd], dim=1))
        if getattr(self, 'pool_fp32', False):
            out = out.float()
        if self.loss == "gauss":
            means = out[:, : self.n_params]
            log_sigmas = out[:, self.n_params:].clamp(-7, 5)
            return means, torch.exp(log_sigmas)
        if self.loss == "gauss_full":                    # single full-covariance Gaussian, no bottleneck
            with torch.autocast("cuda", enabled=False):
                o = out.float()
                means, tri = o[:, : self.n_params], o[:, self.n_params:]
                L = o.new_zeros(o.shape[0], self.n_params, self.n_params)
                L[:, self.tri_row, self.tri_col] = tri
                diag = torch.diagonal(L, dim1=-2, dim2=-1)
                L = L - torch.diag_embed(diag) + torch.diag_embed(torch.exp(diag.clamp(-7, 5)))
            return {"summary": means, "logits": o.new_zeros(o.shape[0], 1), "mix_means": means[:, None, :], "chol": L[:, None]}
        with torch.autocast("cuda", enabled=False):      # keep the density head in fp32
            t = out.float()
            logits, means, L = self.mdn(t)
        return {"summary": t, "logits": logits, "mix_means": means, "chol": L}


def nll_loss(means, sigmas, y):
    return torch.mean(torch.sum(((means - y) / sigmas) ** 2 + 2 * torch.log(sigmas), dim=1))


def compute_loss(out, y, loss_type):
    if loss_type == "gauss":
        return nll_loss(out[0].float(), out[1].float(), y)
    return -mdn_log_prob(out["logits"], out["mix_means"], out["chol"], y).mean()


def log_pred_density(out, y, loss_type):
    """mean log q(y | x) in standardized label units - comparable across the two losses"""
    if loss_type == "gauss":
        m, s_ = out[0].float(), out[1].float()
        return (-0.5 * (((y - m) / s_) ** 2 + 2 * torch.log(s_) + math.log(2 * math.pi))).sum(1).mean()
    return mdn_log_prob(out["logits"], out["mix_means"], out["chol"], y).mean()


def point_estimate(out, loss_type):
    if loss_type == "gauss":
        return out[0].float(), out[1].float()
    return mdn_moments(out["logits"], out["mix_means"], out["chol"])


def recalibrate_bn(model, loader, device, n_batches):
    """Precise BN: recompute running stats as a plain average over n_batches training
    batches (fixes eval-mode drift of momentum-tracked statistics at high LR)."""
    bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bn_layers:
        return
    saved = [m.momentum for m in bn_layers]
    for m in bn_layers:
        m.reset_running_stats()
        m.momentum = None
    model.train()
    with torch.no_grad():
        for i, (X, _) in enumerate(loader):
            if i >= n_batches:
                break
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(X.to(device, non_blocking=True))
    for m, mom in zip(bn_layers, saved):
        m.momentum = mom
    model.eval()


def setup_distributed():
    """torchrun sets RANK/WORLD_SIZE/LOCAL_RANK; single-process run otherwise."""
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return dist.get_rank(), dist.get_world_size(), local_rank
    return 0, 1, 0


def build_model(config):
    """Reconstruct a model from saved args, including older CNN checkpoints."""
    from architectures import ARCHITECTURES, build_alternative
    architecture = config.get('architecture', 'resnet18')
    if architecture == 'bagnet':
        from bagnet_jax import reference_model
        return reference_model(config, config['bagnet_reference'])
    if architecture not in ARCHITECTURES:
        raise ValueError(f'Unknown architecture: {architecture}')
    if architecture == 'resnet18':
        model = CosmoCNN(n_params=config.get('n_params', 2), width=config.get('width', 64),
                         norm=config.get('norm', 'bn'), loss=config.get('loss', 'gauss'),
                         summary_dim=config.get('summary_dim'), mdn_k=config.get('mdn_k', 8))
        model.pool_fp32 = config.get('pool_fp32', False)
        return model
    if config.get('loss', 'gauss') not in ('gauss', 'gauss_full'):
        raise ValueError('Alternative backbones require a Gaussian head')
    return build_alternative(architecture, config.get('n_params', 2), loss=config.get('loss', 'gauss'))


def realization_split(n_realizations, val_frac=.2, n_folds=0, val_fold=0, split_seed=42):
    """Split whole skies; model initialization seeds never alter the partition."""
    perm = np.random.default_rng(split_seed).permutation(n_realizations)
    if n_folds:
        if not 2 <= n_folds <= n_realizations or not 0 <= val_fold < n_folds:
            raise ValueError('Require 2 <= n_folds <= n_realizations and a valid val_fold')
        folds = np.array_split(perm, n_folds)
        return (np.sort(np.concatenate([f for i, f in enumerate(folds) if i != val_fold])),
                np.sort(folds[val_fold]))
    if val_fold != 0 or not 0 < int(n_realizations * val_frac) < n_realizations:
        raise ValueError('Invalid holdout fraction or val_fold without n_folds')
    n_val = int(n_realizations * val_frac)
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])


def main():
    from architectures import ARCHITECTURES
    p = argparse.ArgumentParser()
    p.add_argument('--architecture', choices=(*ARCHITECTURES, 'bagnet'), default='resnet18')
    p.add_argument('--bagnet_reference', help='Frozen reference implementation for the RF35 BagNet')
    p.add_argument('--bag_convs', default='1,1,1,1')
    p.add_argument('--bag_pw', type=int, default=2)
    p.add_argument('--masked_pool', action='store_true')
    p.add_argument('--head_dropout', type=float, default=.1)
    p.add_argument('--feat_dropout', type=float, default=0.)
    p.add_argument('--selection_metric', choices=['r2', 'phase1_score', 'lppd'], default='r2')
    p.add_argument('--eval_fp32', action='store_true', help='Disable autocast for checkpoint evaluation')
    p.add_argument('--pool_fp32', action='store_true', help='Use FP32 feature moments in the baseline CNN')
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument('--stop_after_epoch', type=int, default=0,
                   help='Stop after this many total epochs without shortening the LR schedule; 0 runs all epochs')
    p.add_argument("--batch_size", type=int, default=64, help="per GPU")
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument('--n_folds', type=int, default=0, help='Whole-sky cross-validation; 0 uses val_frac')
    p.add_argument('--val_fold', type=int, default=0)
    p.add_argument('--split_seed', type=int, default=42)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--norm", default="bn", choices=["bn", "gn"])
    p.add_argument("--loss", default="gauss", choices=["gauss", "gauss_full", "vmim"],
                   help="gauss: diagonal-Gaussian NLL head; gauss_full: full-covariance Gaussian NLL head; "
                        "vmim: summary bottleneck + Gaussian-mixture density")
    p.add_argument("--mdn_k", type=int, default=8, help="mixture components for --loss vmim")
    p.add_argument("--summary_dim", type=int, default=None, help="summary dim for --loss vmim (default n_params)")
    p.add_argument("--warmup", type=int, default=0, help="linear LR warmup epochs before cosine")
    p.add_argument("--ema", type=float, default=0.0, help="EMA decay for eval weights (0 = off)")
    p.add_argument("--eval_raw", action="store_true",
                   help="evaluate/select on the live weights even when --ema is on (EMA still tracked)")
    p.add_argument("--flip", action="store_true", help="random flip augmentation (map and mask together)")
    p.add_argument("--n_params", type=int, default=2, choices=[2, 4, 5],
                   help="2: Omega_m, S_8; 4: also T_AGN, f0; 5: also dz")
    p.add_argument("--holdout_cosmo", type=int, default=0,
                   help="number of cosmologies held out entirely (unseen-cosmology test set)")
    p.add_argument("--holdout_seed", type=int, default=42)
    p.add_argument("--train_set", default="phase2", choices=list(DATASETS),
                   help="which simulation set to train on")
    p.add_argument("--xsim_eval", action="store_true",
                   help="also evaluate on the OTHER phase's maps: held-out cosmologies (all "
                        "realizations) and seen cosmologies (val realizations)")
    p.add_argument("--seed", type=int, default=None, help="torch seed for init/shuffling (default: random)")
    p.add_argument("--precise_bn", type=int, default=0,
                   help="recompute BN stats over this many train batches before each validation (0 = off)")
    p.add_argument("--resume", default="auto", choices=["auto", "none"],
                   help="auto: continue from <out_dir>/last_checkpoint.pt if present")
    p.add_argument("--save_epoch_weights", action="store_true",
                   help="archive both live and evaluation weights after every completed epoch")
    p.add_argument("--out_dir", default="/pscratch/sd/d/dkn16/fair_universe_wl/runs/cnn_v1")
    args = p.parse_args()
    if args.stop_after_epoch < 0 or args.stop_after_epoch > args.epochs:
        p.error('--stop_after_epoch must be between 0 and --epochs')
    if args.architecture == 'bagnet' and (not args.bagnet_reference or not args.masked_pool):
        p.error('BagNet requires --bagnet_reference and --masked_pool')
    train_idx, val_idx = realization_split(NREAL, args.val_frac, args.n_folds,
                                           args.val_fold, args.split_seed)

    rank, world, local_rank = setup_distributed()
    if args.seed is not None:
        torch.manual_seed(args.seed * 1000 + rank)
        np.random.seed(args.seed * 1000 + rank)
        random.seed(args.seed * 1000 + rank)
    is_main = rank == 0
    device = torch.device(f"cuda:{local_rank}")
    torch.backends.cudnn.benchmark = True
    if args.eval_fp32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def log(*a):
        if is_main:
            print(*a, flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    args_path = os.path.join(args.out_dir, 'args.json')
    if args.resume == 'auto' and os.path.exists(args_path):
        previous = json.load(open(args_path))
        for key in ('architecture', 'loss', 'n_params', 'train_set', 'seed', 'epochs', 'batch_size', 'lr',
                    'weight_decay', 'val_frac', 'holdout_cosmo', 'selection_metric', 'eval_fp32', 'pool_fp32'):
            if key in previous and previous[key] != getattr(args, key):
                raise ValueError(f'Resume configuration changed: {key}')
        for key, default in [('n_folds', 0), ('val_fold', 0), ('split_seed', 42)]:
            if previous.get(key, default) != getattr(args, key):
                raise ValueError(f'Resume configuration changed: {key}')
    if is_main:
        with open(args_path, 'w') as stream:
            json.dump(vars(args), stream, indent=2)
    log(f"world size {world}, per-GPU batch {args.batch_size}, global batch {args.batch_size*world}")

    # ---------------- data ----------------
    t0 = time.time()
    ds_train = DATASETS[args.train_set]
    mask = np.load(os.path.join(ds_train["dir"], MASK_FILE))
    flat = np.load(os.path.join(ds_train["dir"], ds_train["kappa"]))  # (101, 256, n_masked_pix) f16
    log(f"train set {args.train_set}: loaded masked kappa {flat.shape} {flat.dtype} in {time.time()-t0:.0f}s")
    kappa = np.zeros((NCOSMO, NREAL, *SHAPE), dtype=np.float16)
    kappa[:, :, mask] = flat
    del flat

    label = np.load(os.path.join(ds_train["dir"], ds_train["label"])).reshape(NCOSMO, NREAL, -1)
    names = PARAM_NAMES[: args.n_params]
    y_all = label[:, :, : args.n_params].astype(np.float32)  # (101, 256, n_params)
    log("labels " + ", ".join(f"{n} [{y_all[..., j].min():.3f}, {y_all[..., j].max():.3f}]"
                              for j, n in enumerate(names)))

    # --- unseen-cosmology test set: hold out whole cosmologies, chosen from the interior of
    # the (Omega_m, S_8) grid so the test is interpolation rather than extrapolation ---
    grid = label[:, 0, :2]
    if args.holdout_cosmo > 0:
        from scipy.spatial import ConvexHull
        hull = set(ConvexHull(grid).vertices.tolist())
        interior = np.array([i for i in range(NCOSMO) if i not in hull and i != 0])  # keep fiducial (idx 0)
        rng_c = np.random.default_rng(args.holdout_seed)
        test_cosmo = np.sort(rng_c.choice(interior, size=args.holdout_cosmo, replace=False))
    else:
        test_cosmo = np.array([], dtype=int)
    train_cosmo = np.array([i for i in range(NCOSMO) if i not in set(test_cosmo.tolist())])
    log(f"held-out cosmologies {test_cosmo.tolist()}: "
        + ", ".join(f"(Om={grid[i,0]:.3f}, S8={grid[i,1]:.3f})" for i in test_cosmo))

    # --- split over realization indices (fixed seed -> identical on every rank / restart) ---
    if is_main:
        np.savez(os.path.join(args.out_dir, "train_test_split.npz"),
                 train_realization_idx=train_idx, val_realization_idx=val_idx,
                 train_cosmo_idx=train_cosmo, test_cosmo_idx=test_cosmo)

    k_train = kappa[np.ix_(train_cosmo, train_idx)].reshape(-1, *SHAPE)
    k_val = kappa[np.ix_(train_cosmo, val_idx)].reshape(-1, *SHAPE)
    k_test = kappa[test_cosmo].reshape(-1, *SHAPE)          # all realizations of unseen cosmologies
    del kappa
    y_train = y_all[train_cosmo][:, train_idx].reshape(-1, args.n_params)
    y_val = y_all[train_cosmo][:, val_idx].reshape(-1, args.n_params)
    y_test = y_all[test_cosmo].reshape(-1, args.n_params)

    y_mean, y_std = y_train.mean(0), y_train.std(0)
    ys_train = (y_train - y_mean) / y_std
    ys_val = (y_val - y_mean) / y_std
    ys_test = (y_test - y_mean) / y_std

    # normalization constant for maps: std of noisy masked pixels (est. on a subsample)
    sub = k_train[::200].astype(np.float32)
    map_std = float(np.sqrt(sub[:, mask].var() + NOISE_SIGMA**2))
    del sub
    log(f"train {k_train.shape}, val {k_val.shape}, test(unseen cosmo) {k_test.shape}, map_std {map_std:.5f}")
    if is_main:
        with open(os.path.join(args.out_dir, "norm.json"), "w") as f:
            json.dump({"map_std": map_std, "label_mean": y_mean.tolist(),
                       "label_std": y_std.tolist(), "noise_sigma": NOISE_SIGMA,
                       "param_names": names, "test_cosmo_idx": test_cosmo.tolist()}, f)

    train_ds = KappaDataset(k_train, ys_train, mask, map_std, train=True, flip=args.flip)
    train_sampler = DistributedSampler(train_ds, shuffle=True, drop_last=True) if world > 1 else None
    train_dl = DataLoader(train_ds, batch_size=args.batch_size,
                          shuffle=(train_sampler is None), sampler=train_sampler,
                          num_workers=args.workers, pin_memory=True,
                          persistent_workers=args.workers > 0, drop_last=True)
    if is_main:
        def make_eval_dl(k, ys, seed_offset):
            ds = KappaDataset(k, ys, mask, map_std, train=False, seed_offset=seed_offset)
            return DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
        val_dl = make_eval_dl(k_val, ys_val, 0)
        test_dl = make_eval_dl(k_test, ys_test, 500_000) if len(k_test) else None
        extra = {}   # name -> (dataloader, y_true): evaluation sets from the other simulation set
        if args.xsim_eval:
            other = "phase1" if args.train_set == "phase2" else "phase2"
            ds_o = DATASETS[other]
            mask_o = np.load(os.path.join(ds_o["dir"], MASK_FILE))
            assert np.array_equal(mask_o, mask), "masks differ between the two phases"
            label_o = np.load(os.path.join(ds_o["dir"], ds_o["label"])).reshape(NCOSMO, NREAL, -1)
            assert np.allclose(label_o[:, 0, :2], grid, atol=1e-6), "cosmology grids differ between phases"
            flat_o = np.load(os.path.join(ds_o["dir"], ds_o["kappa"]), mmap_mode="r")

            def build_xsim(cosmos, reals):
                k = np.zeros((len(cosmos), len(reals), *SHAPE), np.float16)
                k[:, :, mask] = np.asarray(flat_o[np.ix_(cosmos, reals)])
                y = label_o[np.ix_(cosmos, reals)][..., : args.n_params].astype(np.float32)
                return k.reshape(-1, *SHAPE), y.reshape(-1, args.n_params)
            if len(test_cosmo):
                k_xu, y_xu = build_xsim(test_cosmo, np.arange(NREAL))
                extra[f"{other}_unseen"] = (make_eval_dl(k_xu, (y_xu - y_mean) / y_std, 700_000), y_xu)
            k_xs, y_xs = build_xsim(train_cosmo, val_idx)
            extra[f"{other}_seen"] = (make_eval_dl(k_xs, (y_xs - y_mean) / y_std, 800_000), y_xs)
            log("cross-sim eval sets (maps): " + ", ".join(f"{k}={len(v[1])}" for k, v in extra.items()))
        calib_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True) if args.precise_bn else None

    # ---------------- model ----------------
    net = build_model(vars(args)).to(device)
    n_par = sum(q.numel() for q in net.parameters())
    log(f"model params: {n_par/1e6:.2f}M, loss={args.loss}, norm={args.norm}, ema={args.ema}, "
        f"warmup={args.warmup}, flip={args.flip}, precise_bn={args.precise_bn}, eval_raw={args.eval_raw}")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train_dl)
    total_steps, warm_steps = args.epochs * steps_per_epoch, args.warmup * steps_per_epoch

    def lr_lambda(step):
        if step < warm_steps:
            return (step + 1) / warm_steps
        prog = (step - warm_steps) / max(1, total_steps - warm_steps)
        return 0.5 * (1 + np.cos(np.pi * min(1.0, prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)   # stepped per iteration
    ema_net = copy.deepcopy(net).eval() if args.ema > 0 else None
    eval_net = ema_net if (ema_net is not None and not args.eval_raw) else net

    start_epoch, best_r2, best_metric, history = 0, -np.inf, -np.inf, []
    selected_checkpoint = None
    ckpt_path = os.path.join(args.out_dir, "last_checkpoint.pt")
    if args.resume == "auto" and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch, best_r2, history = ck["epoch"] + 1, ck["best_r2"], ck["history"]
        best_metric = ck.get('best_metric', best_r2)
        selected_checkpoint = ck.get('selected')
        if is_main:
            restore_committed_outputs(args.out_dir, ck)
        if ema_net is not None and "ema" in ck:
            ema_net.load_state_dict(ck["ema"])
        log(f"resumed from {ckpt_path} at epoch {start_epoch}")

    model = DDP(net, device_ids=[local_rank]) if world > 1 else net

    end_epoch = args.stop_after_epoch or args.epochs
    for epoch in range(start_epoch, end_epoch):
        torch.cuda.reset_peak_memory_stats(device)
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        t0, tr_loss, nb = time.time(), 0.0, 0
        for X, y in train_dl:
            X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(X)
            loss = compute_loss(out, y, args.loss)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite training loss at epoch {epoch}, batch {nb}')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            if ema_net is not None:
                with torch.no_grad():
                    for pe, pn in zip(ema_net.parameters(), net.parameters()):
                        pe.mul_(args.ema).add_(pn.detach(), alpha=1 - args.ema)
                    for be, bn_ in zip(ema_net.buffers(), net.buffers()):
                        be.copy_(bn_)
            tr_loss += loss.item()
            nb += 1
        t_train = time.time() - t0

        if is_main:
            if calib_dl is not None:
                recalibrate_bn(eval_net, calib_dl, device, args.precise_bn)
            net.eval()
            eval_net.eval()

            def evaluate(dl, y_true):
                preds, sigs, summ, covs, tot, lp, nbt = [], [], [], [], 0.0, 0.0, 0
                with torch.no_grad():
                    for X, y in dl:
                        X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not args.eval_fp32):
                            out = eval_net(X)
                        tot += compute_loss(out, y, args.loss).item()
                        lp += log_pred_density(out, y, args.loss).item()
                        nbt += 1
                        m_, s_ = point_estimate(out, args.loss)
                        preds.append(m_.cpu().numpy())
                        sigs.append(s_.cpu().numpy())
                        if args.loss == 'gauss_full':
                            chol = out['chol'][:,0].float().cpu().numpy().astype(np.float64)
                            chol = chol * y_std.astype(np.float64)[:,None]
                            covs.append(chol @ chol.swapaxes(-1,-2))
                        if args.loss == "vmim":
                            summ.append(out["summary"].cpu().numpy())
                pred = np.concatenate(preds) * y_std + y_mean
                sig = np.concatenate(sigs) * y_std
                info = {"lppd": lp / nbt, "summary": np.concatenate(summ) if summ else None,
                        "covariance": np.concatenate(covs) if covs else None}
                return pred, sig, tot / nbt, r2_score(y_true, pred), np.sqrt(np.mean((y_true - pred) ** 2, axis=0)), info

            pred, sig, va_loss, r2, rmse, info_v = evaluate(val_dl, y_val)
            rec = {"epoch": epoch, "train_loss": tr_loss / nb, "val_loss": va_loss,
                   "val_lppd": info_v["lppd"], "lr": sched.get_last_lr()[0]}
            rec.update({f"r2_{n}": float(r2[j]) for j, n in enumerate(names)})
            rec.update({f"rmse_{n}": float(rmse[j]) for j, n in enumerate(names)})
            rec["val_p1score"] = phase1_score(y_val.astype(np.float64), pred.astype(np.float64), sig.astype(np.float64))
            rec['train_seconds'] = t_train
            rec['val_coverage'] = ((y_val >= pred - sig) & (y_val <= pred + sig)).mean(0).tolist()
            rec['val_standardized_mse'] = (((y_val - pred) / y_std) ** 2).mean(0).tolist()
            rec['parameters'] = n_par
            rec['peak_gpu_memory_bytes'] = torch.cuda.max_memory_allocated(device)
            rec['epoch_seconds_before_archiving'] = time.time() - t0
            ep_dir = os.path.join(args.out_dir, "epoch_predictions"); os.makedirs(ep_dir, exist_ok=True)
            np.savez(os.path.join(ep_dir, f"val_{epoch:03d}.npz"), y_pred=pred.astype(np.float32), y_sigma=sig.astype(np.float32))
            msg = (f"epoch {epoch:3d} | train {tr_loss/nb:8.4f} | val {va_loss:8.4f} lppd {info_v['lppd']:.3f} | val R2 "
                   + " ".join(f"{n}={r2[j]:.3f}" for j, n in enumerate(names)))
            msg += f" | val P1 {rec['val_p1score']:.6f}"
            if test_dl is not None:
                pred_t, sig_t, te_loss, r2_t, rmse_t, info_t = evaluate(test_dl, y_test)
                rec["test_loss"], rec["test_lppd"] = te_loss, info_t["lppd"]
                rec.update({f"test_r2_{n}": float(r2_t[j]) for j, n in enumerate(names)})
                rec.update({f"test_rmse_{n}": float(rmse_t[j]) for j, n in enumerate(names)})
                rec["test_p1score"] = phase1_score(y_test, pred_t, sig_t)
                np.savez(os.path.join(ep_dir, f"test_{epoch:03d}.npz"), y_pred=pred_t.astype(np.float32), y_sigma=sig_t.astype(np.float32))
                msg += " | unseen-cosmo R2 " + " ".join(f"{n}={r2_t[j]:.3f}" for j, n in enumerate(names))
                msg += f" | P1 {rec['val_p1score']:.3f}/{rec['test_p1score']:.3f}"
            extra_out = {}
            for ename, (edl, ey) in extra.items():
                pe, se, le, r2e, rmsee, ie = evaluate(edl, ey)
                extra_out[ename] = (pe, se, ie)
                rec[f"{ename}_loss"], rec[f"{ename}_lppd"] = le, ie["lppd"]
                rec.update({f"{ename}_r2_{n}": float(r2e[j]) for j, n in enumerate(names)})
                rec.update({f"{ename}_rmse_{n}": float(rmsee[j]) for j, n in enumerate(names)})
                msg += f" | {ename} R2 " + " ".join(f"{n}={r2e[j]:.3f}" for j, n in enumerate(names))
            history.append(rec)
            if args.save_epoch_weights:
                from weight_archive import save_training_weights
                weight_dir = os.path.join(args.out_dir, "epoch_weights")
                weight_path = os.path.join(weight_dir, f"epoch_{epoch:03d}.pt")
                save_training_weights(weight_path, net, eval_net, epoch=epoch,
                                      evaluation_uses_ema=bool(ema_net is not None and not args.eval_raw))
            if epoch == start_epoch:
                with open(os.path.join(args.out_dir, "args.json"), "w") as f:
                    json.dump(vars(args), f, indent=1)
            print(msg + f" | {time.time()-t0:.0f}s", flush=True)

            metric = selection_value(args.selection_metric, r2, rec)
            best_r2 = max(best_r2, float(r2.mean()))
            if not np.isfinite(metric):
                raise FloatingPointError('Nonfinite validation selection metric')
            if metric > best_metric:                   # model selection on validation only
                best_metric = metric
                selected_checkpoint = dict(
                    model={key:value.detach().cpu().clone() for key,value in eval_net.state_dict().items()},
                    metrics=dict(rec, selection_metric=args.selection_metric, selection_value=metric),
                    predictions={})
                def save_preds(fname, y_true, pr, sg, info, **kw):
                    if info.get("summary") is not None:
                        kw["summary"] = info["summary"]
                    if info.get('covariance') is not None:
                        kw['y_covariance'] = info['covariance']
                    selected_checkpoint['predictions'][fname] = dict(y_true=y_true, y_pred=pr, y_sigma=sg,
                                                                    param_names=names, lppd=info["lppd"], **kw)
                save_preds("val_predictions.npz", y_val, pred, sig, info_v)
                if test_dl is not None:
                    save_preds("test_predictions.npz", y_test, pred_t, sig_t, info_t, test_cosmo_idx=test_cosmo)
                for ename, (pe, se, ie) in extra_out.items():
                    save_preds(f"{ename}_predictions.npz", extra[ename][1], pe, se, ie,
                               test_cosmo_idx=test_cosmo if ename.endswith("_unseen") else train_cosmo)
                publish_selected(args.out_dir, selected_checkpoint)
            rec['epoch_seconds'] = time.time() - t0
            with open(os.path.join(args.out_dir, "history.json"), "w") as f:
                json.dump(history, f, indent=1)
            atomic_torch_save({"model": net.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "epoch": epoch,
                        "ema": ema_net.state_dict() if ema_net is not None else None,
                        "best_r2": best_r2, "best_metric": best_metric, "history": history,
                        "selected": selected_checkpoint}, ckpt_path)
        if world > 1:
            dist.barrier()

    log(f"done. best val mean R2 = {best_r2:.4f}")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
