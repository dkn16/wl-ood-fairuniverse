"""
Flax port of wl_challenge/train_cnn.py::CosmoCNN with BatchNorm folded into the convolutions.

A warm-started chain is a plain BN-free CNN: conv(+bias) -> SiLU residual blocks, mean+std
global pooling, MLP head predicting means and either log-sigmas or a Cholesky factor.
All parameters are sampled by the BNN.
Input layout is NCHW (B, 2, 1424, 176) as in the PyTorch code; converted to NHWC internally.
"""
import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn

BN_EPS = 1e-5


def _pad(p):
    return [(p, p), (p, p)]


class ResBlock(nn.Module):
    cout: int
    stride: int
    proj: bool

    @nn.compact
    def __call__(self, x):
        s = (self.stride, self.stride)
        h = nn.silu(nn.Conv(self.cout, (3, 3), s, padding=_pad(1), name="conv1")(x))
        h = nn.Conv(self.cout, (3, 3), (1, 1), padding=_pad(1), name="conv2")(h)
        sc = nn.Conv(self.cout, (1, 1), s, padding=_pad(0), name="short")(x) if self.proj else x
        return nn.silu(h + sc)


class CosmoCNNFlax(nn.Module):
    n_params: int = 2
    width: int = 64
    full_covariance: bool = False

    @nn.compact
    def __call__(self, x):                       # x: (B, 2, H, W)
        w = self.width
        h = jnp.transpose(x, (0, 2, 3, 1))       # NHWC
        h = nn.silu(nn.Conv(w, (5, 5), (2, 2), padding=_pad(2), name="stem")(h))
        chans = [w, w, 2 * w, 4 * w, 8 * w]
        for i in range(4):
            h = ResBlock(chans[i + 1], 2, True, name=f"stage{i}_0")(h)
            h = ResBlock(chans[i + 1], 1, False, name=f"stage{i}_1")(h)
        mu = h.mean(axis=(1, 2))
        sd = h.std(axis=(1, 2), ddof=1)          # torch .std() is unbiased
        f = jnp.concatenate([mu, sd], axis=1)
        f = nn.silu(nn.Dense(512, name="fc1")(f))
        f = nn.silu(nn.Dense(128, name="fc2")(f))
        n_scale = self.n_params * (self.n_params + 1) // 2 if self.full_covariance else self.n_params
        out = nn.Dense(self.n_params + n_scale, name="fc3")(f)
        means = out[:, : self.n_params]
        if self.full_covariance:
            row, col = np.tril_indices(self.n_params)
            chol = jnp.zeros((out.shape[0], self.n_params, self.n_params), dtype=out.dtype)
            chol = chol.at[:, row, col].set(out[:, self.n_params:])
            idx = jnp.arange(self.n_params)
            diag = jnp.diagonal(chol, axis1=-2, axis2=-1)
            chol = chol.at[:, idx, idx].set(jnp.exp(jnp.clip(diag, -7, 5)))
            return means, chol
        log_sig = jnp.clip(out[:, self.n_params:], -7, 5)
        return means, jnp.exp(log_sig)


def _fold(sd, conv_key, bn_key):
    """Fold eval-mode BatchNorm into the preceding bias-free conv. Returns (HWIO kernel, bias)."""
    W = sd[conv_key + ".weight"].float().numpy()                        # (O, I, kh, kw)
    g, b = sd[bn_key + ".weight"].float().numpy(), sd[bn_key + ".bias"].float().numpy()
    m, v = sd[bn_key + ".running_mean"].float().numpy(), sd[bn_key + ".running_var"].float().numpy()
    scale = g / np.sqrt(v + BN_EPS)
    Wf = W * scale[:, None, None, None]
    bf = b - m * scale
    return jnp.asarray(np.transpose(Wf, (2, 3, 1, 0))), jnp.asarray(bf)  # -> (kh, kw, I, O)


def _dense(sd, key):
    return {"kernel": jnp.asarray(sd[key + ".weight"].float().numpy().T),
            "bias": jnp.asarray(sd[key + ".bias"].float().numpy())}


def torch_state_dict_to_flax(sd):
    """Convert a CosmoCNN (BatchNorm) state_dict to folded flax params for CosmoCNNFlax."""
    p = {}
    k, b = _fold(sd, "stem.0", "stem.1")
    p["stem"] = {"kernel": k, "bias": b}
    for i in range(4):
        for j in range(2):
            pre = f"stages.{2 * i + j}"
            blk = {}
            k, b = _fold(sd, pre + ".conv1", pre + ".bn1"); blk["conv1"] = {"kernel": k, "bias": b}
            k, b = _fold(sd, pre + ".conv2", pre + ".bn2"); blk["conv2"] = {"kernel": k, "bias": b}
            if j == 0:
                k, b = _fold(sd, pre + ".short.0", pre + ".short.1"); blk["short"] = {"kernel": k, "bias": b}
            p[f"stage{i}_{j}"] = blk
    p["fc1"], p["fc2"], p["fc3"] = _dense(sd, "head.0"), _dense(sd, "head.3"), _dense(sd, "head.5")
    return {"params": p}


def load_warm_start(path, n_params=2, width=64):
    """Load a PyTorch best_model.pt (EMA/precise-BN weights) as folded flax params."""
    import torch
    sd = torch.load(path, map_location="cpu")
    return torch_state_dict_to_flax(sd)


def save_params_npz(params, path):
    """Flatten a nested params dict to an .npz (keys are '/'-joined paths); no torch needed to load."""
    flat = {}
    def rec(d, prefix):
        for k, v in d.items():
            if isinstance(v, dict):
                rec(v, prefix + k + "/")
            else:
                flat[prefix + k] = np.asarray(v, dtype=np.float32)
    rec(params, "")
    np.savez(path, **flat)


def load_params_npz(path):
    d = np.load(path)
    params = {}
    for key in d.files:
        node = params
        parts = key.split("/")
        for p_ in parts[:-1]:
            node = node.setdefault(p_, {})
        node[parts[-1]] = jnp.asarray(d[key])
    return params
