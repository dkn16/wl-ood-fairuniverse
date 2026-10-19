"""
Parameter regressors of the pipeline, run on flat maps (N, n_observed), the format of the challenge's test file.

  DenseNet (4 seeds x 4 flips, 4 parameters Om, S8, T_AGN, f0, full-covariance Gaussian head):
      conditioning of the nuisance flow, covariates of the conditional calibration, predicted-covariance statistic.
  BNN deep ensemble (4 members, Om, S8, full-covariance head):
      conditioning of the cosmology-only flow, covariates of the large-scale map-PS fit, ensemble-epistemic statistic.

Both are the trained PyTorch models of the research pipeline (models/densenet/seed*, models/bnn/seed*), evaluated exactly as
there: fp32, TF32 off, inputs (map / map_std, mask) as two channels, batches of 64 maps.

    python regressors.py --maps <flat .npy> --out <dir> [--noise_seed_base 2000000] [--gpu 0]
writes <out>/densenet.npz  (mean (4 seeds, 4 views, N, 4), cov (4, 4, N, 4, 4)), <out>/bnn.npz (mean (4, N, 2), sig (4, N, 2))
and <out>/split.npz (the split-information regressors, split_run).
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
VIEWS = ("identity", "horizontal", "vertical", "both")
DN_PARAMS = ("Om", "S8", "T_AGN", "f0")


def load_mask():
    return np.load(ROOT / "data" / "WIDE12H_bin2_2arcmin_mask.npy").astype(bool)


def make_input(flat, mask, scale, view):
    """(n, 2, H, W): channel 0 = map / scale inside the mask, channel 1 = mask; flipped for the augmented views."""
    x = np.zeros((len(flat), 2, *mask.shape), np.float32)
    x[:, 0, mask] = np.asarray(flat, np.float32) / scale
    x[:, 1] = mask
    if view in ("horizontal", "both"):
        x = x[:, :, :, ::-1]
    if view in ("vertical", "both"):
        x = x[:, :, ::-1, :]
    return np.ascontiguousarray(x)


def noisy(flat, noise_seed_base, noise_sigma=0.4 / np.sqrt(2 * 30.0 * 2.0 ** 2)):
    """Shape noise for noiseless simulations, seed = base + map index inside the mask (the research pipeline's convention:
    the same noisy maps go to the flows, the regressors and the map power spectrum)."""
    out = np.empty(flat.shape, np.float32); mask = load_mask()
    for i in range(len(flat)):
        rng = np.random.default_rng(noise_seed_base + i)
        out[i] = np.asarray(flat[i], np.float32) + noise_sigma * rng.standard_normal(mask.shape, dtype=np.float32)[mask]
    return out


def torch_setup():
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    return torch


def densenet_member(seed, device):
    torch = torch_setup(); sys.path.insert(0, str(HERE / "densenet"))
    from train_cnn import build_model
    d = ROOT / "models" / "densenet" / f"seed{seed}"; config = json.loads((d / "args.json").read_text()); norm = json.loads((d / "norm.json").read_text())
    assert config["architecture"] == "densenet_g32" and config["n_params"] == 4 and config["loss"] == "gauss_full" and norm["param_names"] == list(DN_PARAMS)
    model = build_model(config).eval(); model.load_state_dict(torch.load(d / "best_model.pt", map_location="cpu", weights_only=True), strict=True)
    return model.to(device), norm


def densenet_physical(output, norm):
    mean = output["mix_means"][:, 0].cpu().numpy().astype(np.float64); chol = output["chol"][:, 0].cpu().numpy().astype(np.float64)
    scale = np.asarray(norm["label_std"], np.float64); mean = mean * scale + np.asarray(norm["label_mean"], np.float64); chol = chol * scale[:, None]
    cov = chol @ chol.swapaxes(-1, -2)
    assert np.isfinite(mean).all() and np.isfinite(cov).all(); np.linalg.cholesky(cov)
    return mean, cov


def bnn_member(seed, device):
    torch = torch_setup(); sys.path.insert(0, str(HERE / "bnn"))
    from train_cnn import CosmoCNN
    d = ROOT / "models" / "bnn" / f"seed{seed}"; norm = json.loads((d / "norm.json").read_text())
    model = CosmoCNN(n_params=2, loss="gauss_full").eval(); model.load_state_dict(torch.load(d / "best_model.pt", map_location="cpu", weights_only=True))
    return model.to(device), norm


def run(flat, out, gpu=0, batch=64, log=print):
    torch = torch_setup(); device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"); mask = load_mask(); N = len(flat); t0 = time.time()
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    # DenseNet: 4 seeds x 4 views
    mean = np.zeros((4, 4, N, 4)); cov = np.zeros((4, 4, N, 4, 4))
    for seed in range(4):
        model, norm = densenet_member(seed, device)
        for v, view in enumerate(VIEWS):
            with torch.inference_mode():
                for s in range(0, N, batch):
                    m, c = densenet_physical(model(torch.from_numpy(make_input(flat[s:s + batch], mask, norm["map_std"], view)).to(device)), norm)
                    mean[seed, v, s:s + batch], cov[seed, v, s:s + batch] = m, c
        log(f"  DenseNet seed {seed}: 4 views done ({time.time() - t0:.0f}s)"); del model
    np.savez(out / "densenet.npz", mean=mean, cov=cov, views=np.array(VIEWS), parameters=np.array(DN_PARAMS))
    # BNN deep ensemble: 4 members, identity view (as in the research pipeline)
    bm = np.zeros((4, N, 2)); bs = np.zeros((4, N, 2))
    sys.path.insert(0, str(HERE / "bnn")); from train_cnn import point_estimate
    for seed in range(4):
        model, norm = bnn_member(seed, device); ls, lm = np.asarray(norm["label_std"]), np.asarray(norm["label_mean"])
        with torch.inference_mode():
            for s in range(0, N, batch):
                tm, ts = point_estimate(model(torch.from_numpy(make_input(flat[s:s + batch], mask, norm["map_std"], "identity")).to(device)), "gauss_full")
                bm[seed, s:s + batch] = tm.cpu().numpy() * ls + lm; bs[seed, s:s + batch] = ts.cpu().numpy() * ls
        log(f"  BNN member {seed} done ({time.time() - t0:.0f}s)"); del model
    np.savez(out / "bnn.npz", mean=bm, sig=bs, parameters=np.array(["Om", "S8"]))
    return conditioning(out)


def conditioning(out):
    """Derived arrays, saved next to the raw predictions:
      cond_dn4ens  (N, 4) DenseNet mean over 4 seeds x 4 views, clipped to the training-label range  [test / holdout maps]
      cond_dn0     (N, 4) DenseNet seed 0, mean over views, clipped                                   [null maps: seeds 1-3 trained on them]
      cond_bnn     (N, 2) BNN ensemble mean (Om, S8)
      cov0         (N, 10) seed-0 predicted covariance, view-averaged: log sigmas + arctanh correlations
      pred0        (N, 4) seed-0 view-averaged prediction (covariate of the covariance statistic)
      bnn_epi      (N,)   0.5 * sum_params log Var_members(mean): the ensemble-epistemic statistic
    """
    out = Path(out); d = np.load(out / "densenet.npz"); b = np.load(out / "bnn.npz"); clip = json.loads((ROOT / "models" / "densenet" / "clip_range.json").read_text())
    lo, hi = np.asarray(clip["lo"]), np.asarray(clip["hi"]); mean, cov = d["mean"], d["cov"]; N = mean.shape[2]
    # null maps: the "seed 0" quantities come from the seed that never trained on the map's realisation (clean_seed.npy, per map,
    # written by build_null.py for the random-sample null; absent = seed 0 for every map, the fold-0 convention)
    seed = np.load(out / "clean_seed.npy") if (out / "clean_seed.npy").exists() else np.zeros(N, int); ar = np.arange(N)
    m0 = mean[seed, :, ar].mean(1); c0 = cov[seed, :, ar].mean(1)                         # (N, 4), (N, 4, 4): view-averaged, clean seed
    sig = np.sqrt(np.diagonal(c0, axis1=1, axis2=2)); corr = c0 / (sig[:, :, None] * sig[:, None, :]); iu = np.triu_indices(4, 1)
    res = {"cond_dn4ens": np.clip(mean.mean((0, 1)), lo, hi).astype(np.float32), "cond_dn0": np.clip(m0, lo, hi).astype(np.float32),
           "cond_bnn": b["mean"].mean(0).astype(np.float32), "cov0": np.column_stack([np.log(sig), np.arctanh(np.clip(corr[:, iu[0], iu[1]], -0.999, 0.999))]),
           "pred0": m0, "bnn_epi": 0.5 * np.log(b["mean"].var(0)).sum(1), "clean_seed": seed}
    np.savez(out / "conditioning.npz", **res)
    for k in ("cond_dn4ens", "cond_dn0", "cond_bnn"):
        np.save(out / f"{k}.npy", res[k])
    return res


SPLIT_DIR = ROOT / "models" / "densenet_split"   # low-/high-pass DenseNets (wl_flowmatching/train_variant.py), seed-0 realisation split


def masked_lowpass(m, k, den, sig):
    """Normalised-convolution Gaussian low-pass inside the mask (exactly as in training)."""
    from scipy.ndimage import gaussian_filter
    return np.where(k > 0, gaussian_filter(m * k, sig, mode="constant") / np.maximum(den, 1e-3), 0.0).astype(np.float32)


def split_run(flat, out, gpu=0, batch=64, log=print, dirs=None, save=True):
    """Split-information regressors: every member of models/densenet_split (variant 'low' = masked Gaussian low-pass of the noisy
    normalised map, 'high' = its complement), 4 flip views averaged. Writes <out>/split.npz: low / high (n_members, N, 4) physical
    means and SI = mean_low - mean_high (N, 4), the split-information difference."""
    torch = torch_setup(); sys.path.insert(0, str(HERE / "densenet")); from train_cnn import build_model
    from scipy.ndimage import gaussian_filter
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"); mask = load_mask(); kf = mask.astype(np.float32); N = len(flat); t0 = time.time()
    res = {"low": [], "high": []}; names = {"low": [], "high": []}
    for d in (sorted(p for p in SPLIT_DIR.iterdir() if (p / "variant.json").exists()) if dirs is None else [Path(x) for x in dirs]):
        var = json.loads((d / "variant.json").read_text()); cfg = json.loads((d / "args.json").read_text()); norm = json.loads((d / "norm.json").read_text())
        kind, sig = var["variant"], float(var["lowpass_sigma_px"]); assert kind in res and cfg["n_params"] == 4 and norm["param_names"] == list(DN_PARAMS)
        model = build_model(cfg).eval(); model.load_state_dict(torch.load(d / "best_model.pt", map_location="cpu", weights_only=True), strict=True); model.to(device)
        den = gaussian_filter(kf, sig, mode="constant"); mean = np.zeros((len(VIEWS), N, 4))
        for s in range(0, N, batch):
            x = make_input(flat[s:s + batch], mask, norm["map_std"], "identity")
            for j in range(len(x)):
                low = masked_lowpass(x[j, 0], kf, den, sig); x[j, 0] = low if kind == "low" else (x[j, 0] - low) * kf
            for v, view in enumerate(VIEWS):
                xv = x[:, :, :, ::-1] if view in ("horizontal", "both") else x
                xv = xv[:, :, ::-1, :] if view in ("vertical", "both") else xv
                with torch.inference_mode():
                    m, _ = densenet_physical(model(torch.from_numpy(np.ascontiguousarray(xv)).to(device)), norm)
                mean[v, s:s + batch] = m
        res[kind].append(mean.mean(0)); names[kind].append(d.name); log(f"  split regressor {d.name} ({kind}, sigma {sig:g} px) done ({time.time() - t0:.0f}s)"); del model
    assert res["low"] and res["high"], f"{SPLIT_DIR}: need low and high members"
    lo, hi = np.stack(res["low"]), np.stack(res["high"]); out = Path(out)
    if not save:
        return lo.mean(0) - hi.mean(0)
    np.savez(out / "split.npz", low=lo, high=hi, SI=lo.mean(0) - hi.mean(0), low_members=np.array(names["low"]), high_members=np.array(names["high"]))
    return lo.mean(0) - hi.mean(0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--maps", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--noise_seed_base", type=int, default=None); ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); flat = np.load(a.maps, mmap_mode="r"); flat = flat[: a.limit] if a.limit else flat
    if a.noise_seed_base is not None:
        flat = noisy(flat, a.noise_seed_base)
    run(flat, a.out, a.gpu); split_run(flat, a.out, a.gpu)


if __name__ == "__main__":
    main()
