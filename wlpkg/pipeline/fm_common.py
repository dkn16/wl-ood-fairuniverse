"""
Shared pieces of the flow-matching pipeline for the FAIR Universe WL challenge.

Conventions (same as the old FlowMatching/ code): t = 0 is Gaussian noise, t = 1 is data,
x_t = (1 - t) x0 + t x1, and the network predicts the velocity v = x1 - x0 directly.
Masked pixels are frozen: the network sees [x_t * mask, mask] and its output is
multiplied by the mask, so masked pixels never move and contribute nothing to the
latent or the likelihood.

Maps are normalised as in wl_challenge/train_cnn.py: noise (n_g = 30) is added inside
the mask, then everything is divided by MAP_STD (the std of noisy observed pixels).
"""

import os

import numpy as np
import torch

from conditional_unet import ContinuousConditionalUNetModel

DATA_DIR = os.environ.get("FM_DATA_DIR", "/pscratch/sd/d/dkn16/fair_universe_wl/public_data")   # env: the packaged pipeline
KAPPA_FILE = "WIDE12H_bin2_2arcmin_kappa_newrealization.npy"
LABEL_FILE = "label_newrealization.npy"
MASK_FILE = "WIDE12H_bin2_2arcmin_mask.npy"
TEST_FILE = "WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy"
RUNS_DIR = os.environ.get("FM_RUNS_DIR", "/pscratch/sd/d/dkn16/fair_universe_wl/fm_runs")

NCOSMO, NREAL = 101, 256
SHAPE = (1424, 176)
# Tile (rows x cols) fed to the flow. Default 88 x 88; a larger-tile run sets FM_TILE, e.g. FM_TILE=176x88, for training
# and for every latent computation of that run (compute_latent_ps.py checks it against the run's config).
BLOCK_H, BLOCK_W = (int(v) for v in os.environ.get("FM_TILE", "88x88").split("x"))
BLOCK = BLOCK_H            # legacy name; both sides for the default square tile
NG, PIX_ARCMIN = 30.0, 2.0
NOISE_SIGMA = float(0.4 / np.sqrt(2 * NG * PIX_ARCMIN**2))   # 0.02582 per pixel (a Python float: under NumPy 2 a np.float64 scalar would upcast float32 maps to float64)
MAP_STD = 0.02820                                      # std of noisy observed pixels (wl_challenge norm.json)
SPLIT_SEED, VAL_FRAC = 42, 0.2


# ----------------------------------------------------------------------------- data helpers
def realization_split(seed=SPLIT_SEED, val_frac=VAL_FRAC):
    """Same 80/20 split over realization indices as wl_challenge/train_cnn.py."""
    perm = np.random.default_rng(seed).permutation(NREAL)
    n_val = int(NREAL * val_frac)
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])


def flow_split(n_holdout=20, seed=SPLIT_SEED):
    """Flow-model split: hold out the first n_holdout realizations of the same seed-42
    permutation, so the held-out maps are a subset of the CNN's held-out set (clean for
    calibrating the combined CNN + flow pipeline). n_holdout=20 -> 2020 held-out maps."""
    perm = np.random.default_rng(seed).permutation(NREAL)
    return np.sort(perm[n_holdout:]), np.sort(perm[:n_holdout])


def load_mask():
    return np.load(os.path.join(DATA_DIR, MASK_FILE))


def load_labels():
    return np.load(os.path.join(DATA_DIR, LABEL_FILE)).reshape(NCOSMO, NREAL, -1)


# label columns: 0 Om, 1 S8, 2 T_AGN, 3 f0, 4 dz (dz is per map and unpredictable; not used)
COND_COLS = {"none": [], "cosmo": [0, 1], "cosmo_nuis": [0, 1, 2, 3]}


def load_kappa_full(mask):
    """(101, 256, 1424, 176) float16 noiseless maps, zero outside the mask."""
    flat = np.load(os.path.join(DATA_DIR, KAPPA_FILE))
    kappa = np.zeros((NCOSMO, NREAL, *SHAPE), dtype=np.float16)
    kappa[:, :, mask] = flat
    return kappa


# The three 88x88 blocks the 17-block grid misses (6 Oct): the lower part of the observed 'tongue' (64 % observed each) and the
# bottom of the strip (86 %, overlaps the last grid block by 4 rows). 17 blocks hold 85.9 % of the observed pixels, 20 hold 98.2 %;
# the rest would need blocks < 11 % observed, outside the training-crop range (>= 60 %). The latent null is 11-14 % narrower with 20.
EXTRA_BLOCKS = [(812, 88), (900, 88), (1336, 0)]
# Number of 88x88 blocks per map: 20 (default since 6 Oct) or FM_BLOCKS=17 for the layout of the files computed before.
NBLOCKS = int(os.environ.get("FM_BLOCKS", "20"))


def fixed_block_grid(nblocks=None):
    """Block origins (row, col) fed to the flow. 88x88: the 17-block layout of the old pipeline (rows 20+88i, cols 88j, column
    j=1 only for the two 'tongue' rows i = 7, 8) plus, for 20 blocks (the default), EXTRA_BLOCKS."""
    if (BLOCK_H, BLOCK_W) == (176, 88):      # 8 tiles down column 0 + 3 in column 88 at the widening: 99.1 % of observed pixels
        return [(176 * i, 0) for i in range(8)] + [(528, 88), (704, 88), (880, 88)]
    if (BLOCK_H, BLOCK_W) != (88, 88):       # generic: non-overlapping tiles that are at least 30 % observed
        m = load_mask()
        return [(r, c) for r in range(0, SHAPE[0] - BLOCK_H + 1, BLOCK_H) for c in range(0, SHAPE[1] - BLOCK_W + 1, BLOCK_W)
                if m[r:r + BLOCK_H, c:c + BLOCK_W].mean() >= 0.3]
    skip_j1 = {0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16}
    grid = []
    for i in range((SHAPE[0] - 20) // BLOCK):
        for j in range(SHAPE[1] // BLOCK):
            if i in skip_j1 and j == 1:
                continue
            grid.append((20 + BLOCK * i, BLOCK * j))
    n = NBLOCKS if nblocks is None else nblocks
    assert n in (17, 20), f"FM_BLOCKS must be 17 or 20, got {n}"
    return grid + (EXTRA_BLOCKS if n == 20 else [])


def crop_positions(mask, block=None, stride=4, min_valid=0.6):
    """All (row, col) crop origins on a stride grid whose block has >= min_valid observed pixels.
    block: side of a square crop, or (rows, cols); default the configured tile."""
    bh, bw = (BLOCK_H, BLOCK_W) if block is None else ((block, block) if np.isscalar(block) else block)
    m = mask.astype(np.int64)
    integral = np.zeros((SHAPE[0] + 1, SHAPE[1] + 1), np.int64)
    integral[1:, 1:] = m.cumsum(0).cumsum(1)
    pos = []
    for r in range(0, SHAPE[0] - bh + 1, stride):
        for c in range(0, SHAPE[1] - bw + 1, stride):
            n = integral[r + bh, c + bw] - integral[r, c + bw] - integral[r + bh, c] + integral[r, c]
            if n >= min_valid * bh * bw:
                pos.append((r, c))
    return np.array(pos, dtype=np.int32)


def noisy_scaled(block, mask_block, rng):
    """Add shape noise inside the mask and normalise. block: float32 (88,88) noiseless."""
    noise = rng.standard_normal(block.shape, dtype=np.float32)
    return (block + NOISE_SIGMA * noise * mask_block) / MAP_STD


# ----------------------------------------------------------------------------- model
def build_model(cond, width=128, in_ch=2, dropout=0.1, param="v", cond_dim=2, out_ch=1):
    """Customized ADM UNet; in_ch=2 -> [x_t * mask, mask], one output channel (out_ch generated channels + the mask = in_ch).
    param='v': the output is the velocity x1 - x0 (standard CFM).
    param='x': the output is x1_hat (JiT-style x-prediction); v = (x1_hat - x_t) / (1 - t)."""
    model = ContinuousConditionalUNetModel(
        image_size=BLOCK,
        in_channels=in_ch,
        model_channels=width,
        out_channels=out_ch,
        num_res_blocks=2,
        attention_resolutions=(4, 8),         # attention after 4x and 8x downsampling (22x22 and 11x11 for an 88-px tile)
        dropout=dropout,
        channel_mult=[2, 2, 2, 2],
        condition_dim=cond_dim if cond else None,
        num_heads=4,
        num_head_channels=64,
        use_scale_shift_norm=True,
    )
    model.param = param
    return model


T_SCALE = 1000.0   # the sinusoidal timestep embedding expects DDPM-style integer times, not t in [0, 1]
X_CLIP_TRAIN = 0.05   # JiT: clip of (1 - t) in the x -> v division during training
X_CLIP_INFER = 1e-3   # tighter clip for integration; the latent ODE starts at t = 1 - X_CLIP_INFER


def model_param(model):
    return getattr(model, "param", None) or getattr(getattr(model, "module", None), "param", "v")


def velocity(model, x, mask, t, y=None, clip=X_CLIP_INFER):
    """Masked velocity field. t: float or (B,) tensor in [0, 1]."""
    if not torch.is_tensor(t):
        t = torch.full((x.shape[0],), float(t), device=x.device)
    inp = torch.cat([x * mask, mask], dim=1)
    out = model(t * T_SCALE, inp, y) * mask
    if model_param(model) == "x":
        one_m_t = (1 - t).clamp(min=clip).view(-1, 1, 1, 1)
        out = (out - x * mask) / one_m_t
    return out


def sample_t(n, device, dist="uniform", generator=None):
    """Training time distribution: uniform, or JiT's logit-normal(-0.8, 0.8)."""
    if dist == "uniform":
        return torch.rand(n, device=device, generator=generator)
    return torch.sigmoid(-0.8 + 0.8 * torch.randn(n, device=device, generator=generator))


def _group_norm_bf16(self, x):
    if torch.is_autocast_enabled("cuda"):
        with torch.autocast("cuda", enabled=False):
            return torch.nn.functional.group_norm(x.to(torch.bfloat16), self.num_groups, self.weight.to(torch.bfloat16),
                                                  self.bias.to(torch.bfloat16), self.eps)
    return torch.nn.functional.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)


def groupnorm_bf16(model):
    """Inference speed-up under bf16 autocast (17 Oct): GroupNorm on the bf16 activations (fp32 statistics inside the kernel) instead of
    autocast's fp32 round trip, which made the UNet memory-bound (casts and fp32 elementwise ops were ~65 % of the GPU time). 1.25x on
    an A100; network output changed by 1.6e-3 relative (bf16 rounding)."""
    for m in model.modules():
        if isinstance(m, torch.nn.GroupNorm):
            m.forward = _group_norm_bf16.__get__(m)
    return model


def _time_grid(t0, t1, steps, grid):
    """Step times from t0 to t1: uniform in t ("t"), in log(1 - t) ("logs"), in rho = 1 / (1 - t) ("rho"), or polynomially
    clustered at the start ("p<k>": t = t0 + (t1 - t0) s^k) or at the end ("q<k>": t = t1 + (t0 - t1) (1 - s)^k)."""
    s = np.linspace(0.0, 1.0, steps + 1)
    if grid == "t":
        return t0 + (t1 - t0) * s
    if grid == "logs":
        return 1 - np.exp(np.log(1 - t0) + (np.log(1 - t1) - np.log(1 - t0)) * s)
    if grid == "rho":
        return 1 - 1 / (1 / (1 - t0) + (1 / (1 - t1) - 1 / (1 - t0)) * s)
    if grid[0] == "p":
        return t0 + (t1 - t0) * s ** float(grid[1:])
    if grid[0] == "q":
        return t1 + (t0 - t1) * (1 - s) ** float(grid[1:])
    raise ValueError(grid)


@torch.no_grad()
def integrate_xpred(model, x, mask, y=None, t0=0.95, t1=0.0, steps=10, grid="t"):
    """Multistep solver for x-prediction models on the interpolant x_t = t x + (1 - t) eps (one network evaluation per step).
    In y = x_t / (1 - t) and rho = 1 / (1 - t) the probability-flow ODE dx/dt = (x_hat - x) / (1 - t) becomes dy/drho = x_hat:
    the stiff 1 / (1 - t) factor is integrated exactly and only the denoised prediction x_hat is extrapolated (linearly in rho
    from the last two evaluations; the first step holds x_hat constant, i.e. DDIM). This is the data-prediction form of
    DPM-Solver++(2M), with rho = alpha / sigma + 1 in place of exp(lambda)."""
    assert model_param(model) == "x", "integrate_xpred needs an x-prediction model"
    ts = _time_grid(t0, t1, steps, grid); rho = 1 / (1 - ts)
    yv = x / (1 - ts[0]); xh_prev = None
    for i in range(steps):
        t = torch.full((x.shape[0],), float(ts[i]), device=x.device)
        xh = model(t * T_SCALE, torch.cat([yv * (1 - ts[i]) * mask, mask], dim=1), y) * mask
        h = rho[i + 1] - rho[i]
        d = xh if xh_prev is None else xh + (h / (rho[i] - rho[i - 1]) / 2) * (xh - xh_prev)
        yv = yv + h * d; xh_prev = xh
    return yv * (1 - ts[-1])


@torch.no_grad()
def integrate_ab2(model, x, mask, y=None, t0=0.95, t1=0.0, steps=10, grid="t"):
    """Variable-step 2nd-order Adams-Bashforth on the velocity (one network evaluation per step; Euler first step)."""
    ts = _time_grid(t0, t1, steps, grid); v_prev = None
    for i in range(steps):
        v = velocity(model, x, mask, float(ts[i]), y); h = ts[i + 1] - ts[i]
        x = x + h * (v if v_prev is None else v + (h / (ts[i] - ts[i - 1]) / 2) * (v - v_prev)); v_prev = v
    return x


@torch.no_grad()
def integrate(model, x, mask, y=None, t0=0.0, t1=1.0, steps=100, method="midpoint"):
    """Integrate dx/dt = v(x, t) from t0 to t1 (either direction) with fixed steps."""
    if method.startswith("dpm2"):        # dpm2[_<grid>]: see integrate_xpred and _time_grid
        return integrate_xpred(model, x, mask, y, t0, t1, steps, method.split("_")[1] if "_" in method else "t")
    if method.startswith("ab2_"):        # ab2_<grid>: variable-step AB2 (plain "ab2", uniform in t, below)
        return integrate_ab2(model, x, mask, y, t0, t1, steps, method.split("_")[1])
    dt = (t1 - t0) / steps
    for i in range(steps):
        t = t0 + i * dt
        if method == "euler":
            x = x + velocity(model, x, mask, t, y) * dt
        elif method == "midpoint":
            xm = x + velocity(model, x, mask, t, y) * (dt / 2)
            x = x + velocity(model, xm, mask, t + dt / 2, y) * dt
        elif method == "ab2":                # 2nd-order Adams-Bashforth: one network evaluation per step (Euler first step)
            v = velocity(model, x, mask, t, y)
            x = x + (v if i == 0 else 1.5 * v - 0.5 * v_prev) * dt
            v_prev = v
        else:
            raise ValueError(method)
    return x


def sample(model, mask, y=None, steps=100, method="midpoint", generator=None):
    x0 = torch.randn(mask.shape, device=mask.device, generator=generator) * mask
    return integrate(model, x0, mask, y, 0.0, 1.0, steps, method)


def latent(model, x1, mask, y=None, steps=100, method="midpoint", generator=None, t_start=None, eps=None):
    """Data -> noise. For x-prediction the field is singular at t = 1, so the ODE starts at
    t_start < 1 on the exact interpolant x_t = t*x1 + (1-t)*eps.

    For x-models t_start defaults to 1 - X_CLIP_TRAIN = 0.95, i.e. the edge of the regime the
    model was actually trained on ((1-t) clipped at 0.05, logit-normal t with P(t > 0.95) ~ 0).
    Starting closer to 1 extrapolates, and the 1/(1-t) factor amplifies x_hat errors by up to
    1000x: measured on fm_uncond_xpred_v1/ema_step25000, t0 = 0.999 gives ||z||^2/n = 0.79,
    a latent PS tilted to 0.74 of white at high k and kurtosis 3.11, while t0 = 0.95 and 0.90
    both give 1.00, a flat PS ratio and kurtosis 3.00."""
    x1 = x1 * mask
    if model_param(model) == "x":
        t0 = (1.0 - X_CLIP_TRAIN) if t_start is None else t_start
        if eps is None:
            eps = torch.randn(x1.shape, device=x1.device, generator=generator)
        return integrate(model, t0 * x1 + (1 - t0) * eps * mask, mask, y, t0, 0.0, steps, method)
    t0 = 1.0 if t_start is None else t_start
    if t0 != 1.0 and eps is None:
        eps = torch.randn(x1.shape, device=x1.device, generator=generator)
    x_t = x1 if t0 == 1.0 else t0 * x1 + (1 - t0) * eps * mask
    return integrate(model, x_t, mask, y, t0, 0.0, steps, method)


# ----------------------------------------------------------------------------- statistics
PATH_BINS = 20     # time bins of the trajectory statistics saved with the Jacobian term


def latent_with_logdet(model, x1, mask, y=None, steps=100, t_start=None, eps=None, probes=None, amp=False):
    """Data -> noise as `latent` (midpoint only), plus the Jacobian term of the trajectory.

    Returns (z, logdet, path).
    path[b, tb, :] = trajectory statistics in PATH_BINS equal time bins (DiffPath, Heng et al. 2024, transposed to flow
    matching: the velocity plays the role of the noise prediction): per-pixel means of v, v^2, v^3 (rate of change) and of
    dv/dt, (dv/dt)^2, (dv/dt)^3 (curvature; finite difference of consecutive midpoint velocities), averaged in the bin.
    logdet[b, k] = int_0^{t0} div v(x_t, t) dt for block b, estimated with probe k
    (Hutchinson: e^T (dv/dx) e by one vector-Jacobian product per probe at the midpoint evaluation of every step).
    probes: (B, K, 1, H, W), e.g. Rademacher signs times the mask (masked pixels are frozen and contribute nothing).
    With n observed pixels, log p_{t0}(x_{t0}) = -||z||^2/2 - (n/2) log(2 pi) - logdet.
    amp=True runs the network in bfloat16 as the standard latent pass does (identical z up to rounding)."""
    x1 = x1 * mask
    if model_param(model) == "x":
        t0 = (1.0 - X_CLIP_TRAIN) if t_start is None else t_start
    else:
        t0 = 1.0 if t_start is None else t_start
    if t0 != 1.0:
        if eps is None:
            eps = torch.randn(x1.shape, device=x1.device)
        x = t0 * x1 + (1 - t0) * eps * mask
    else:
        x = x1
    dt = (0.0 - t0) / steps
    K = probes.shape[1]
    acc = torch.zeros((len(x), K), device=x.device, dtype=torch.float64)
    on = amp and x.device.type == "cuda"
    path = torch.zeros((len(x), PATH_BINS, 6), device=x.device, dtype=torch.float64)
    cnt = torch.zeros((PATH_BINS, 2), device=x.device, dtype=torch.float64)
    npx = mask.sum(dim=(1, 2, 3)).double()
    prev = None
    for i in range(steps):
        t = t0 + i * dt
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=on):
            xm = (x + velocity(model, x, mask, t, y).float() * (dt / 2)).detach()
        xm.requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=on):
            v = velocity(model, xm, mask, t + dt / 2, y).float()
        for k in range(K):
            e = probes[:, k]
            g = torch.autograd.grad((v * e).sum(), xm, retain_graph=k < K - 1)[0]
            acc[:, k] += (g * e).sum(dim=(1, 2, 3)).double() * (-dt)
        vd = v.detach().double()
        tb = min(i * PATH_BINS // steps, PATH_BINS - 1)
        path[:, tb, 0] += vd.sum(dim=(1, 2, 3)) / npx
        path[:, tb, 1] += (vd ** 2).sum(dim=(1, 2, 3)) / npx
        path[:, tb, 2] += (vd ** 3).sum(dim=(1, 2, 3)) / npx
        cnt[tb, 0] += 1
        if prev is not None:
            dv = (vd - prev) / abs(dt)
            path[:, tb, 3] += dv.sum(dim=(1, 2, 3)) / npx
            path[:, tb, 4] += (dv ** 2).sum(dim=(1, 2, 3)) / npx
            path[:, tb, 5] += (dv ** 3).sum(dim=(1, 2, 3)) / npx
            cnt[tb, 1] += 1
        prev = vd
        x = x + v.detach() * dt
    path[:, :, :3] /= cnt[None, :, :1].clamp(min=1)
    path[:, :, 3:] /= cnt[None, :, 1:].clamp(min=1)
    return (x * mask).detach(), acc, path.float()


def radial_power_spectrum(x):
    """Per-block radially averaged power spectrum, same binning as the old pipeline.
    x: (B, 1, H, W) -> k (n_bins,), P (B, n_bins) with P = |FFT|^2 / (H W) averaged per integer-k ring."""
    B, C, H, W = x.shape
    if H != W:                               # rectangular tile: ring index = |f| * max(H, W), f in cycles per pixel
        P2 = torch.fft.fftn(x, dim=(-2, -1)).abs() ** 2 / (H * W)
        f = torch.sqrt(torch.fft.fftfreq(H, device=x.device)[:, None] ** 2 + torch.fft.fftfreq(W, device=x.device)[None, :] ** 2)
        kbin = torch.round(f * max(H, W)).long().view(-1)
        nb = int(kbin.max()) + 1
        P = torch.zeros(B, nb, device=x.device)
        P.index_add_(1, kbin, P2.view(B, -1))
        P = P / torch.bincount(kbin, minlength=nb).clamp(min=1)
        return torch.arange(nb, device=x.device).float() * (2 * np.pi / max(H, W)), P
    P2 = torch.fft.fftshift(torch.fft.fftn(x, dim=(-2, -1)).abs() ** 2 / (H * W), dim=(-2, -1))
    kx = torch.arange(-W // 2, W // 2, device=x.device)
    ky = torch.arange(-H // 2, H // 2, device=x.device)
    kx, ky = torch.meshgrid(kx, ky, indexing="ij")
    kbin = torch.round(torch.sqrt(kx**2 + ky**2).float()).long().view(-1)
    nb = int(kbin.max()) + 1
    P = torch.zeros(B, nb, device=x.device)
    P.index_add_(1, kbin, P2.view(B, -1))
    P = P / torch.bincount(kbin, minlength=nb).clamp(min=1)
    k = torch.arange(nb, device=x.device).float() * (2 * np.pi / H)
    return k, P
