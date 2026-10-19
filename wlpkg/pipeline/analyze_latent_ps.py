"""
Turn latent power spectra into calibrated OoD scores.

    python analyze_latent_ps.py --run fm_cond_vpred_v1                  # calibrate + self-check
    python analyze_latent_ps.py --run fm_cond_vpred_v1 --test latent_test.npz

Statistics per map (all built only from in-distribution held-out data):
  chi2_ps  Mahalanobis distance of the map's latent power spectrum (averaged over the 17
           blocks, each divided by that block's masked-white-noise reference, then averaged
           into a few log-spaced k-bands) from the InD mean, with a Ledoit-Wolf shrunk
           covariance -- captures any tilt or excess/deficit of power at any scale.
  z2       |z|^2 / n_valid, the simplest typicality statistic (chi^2_d under the null).
  kurt     kurtosis of the latent pixels, sensitive to non-Gaussian residual structure.

The held-out maps are split in half: one half defines the reference (mean, covariance, and
the null distribution of each statistic), the other half is used to verify that the resulting
p-values are uniform. The null distribution is built out-of-sample by K-fold: each calibration
map's statistic uses a reference fitted on the other folds, so it is directly comparable to a
test map's statistic. Without this the null is biased low and every unseen map looks anomalous. A p-value is the fraction of calibration maps with a statistic at least
as extreme, so the OoD score submitted to Codabench is -p (higher = more anomalous).
"""

import argparse
import json
import os

import numpy as np

import fm_common as C

try:
    from sklearn.covariance import LedoitWolf
    HAVE_SKLEARN = True
except ImportError:
    HAVE_SKLEARN = False


def band_average(ratio, nband):
    """Average the per-k ratio into nband log-spaced k-bands (fewer features than calibration
    maps keeps the covariance estimate well conditioned)."""
    nk = ratio.shape[1]
    edges = np.unique(np.round(np.geomspace(1, nk, nband + 1)).astype(int))
    return np.column_stack([ratio[:, a - 1:b].mean(axis=1) for a, b in zip(edges[:-1], edges[1:])])


def map_features(f, kmin=1, kmax=None):
    """Per-map feature vectors from a latent_*.npz file.

    Returns (ratio, z2, kurt): ratio (N, nk) = block-averaged PS / white-noise PS,
    z2 (N,) = mean |z|^2/n over blocks, kurt (N,) = kurtosis of the map's latent pixels.
    """
    d = np.load(f)
    ps, white = d["ps"].astype(np.float64), d["ps_white"].astype(np.float64)
    nk = ps.shape[-1] if kmax is None else min(kmax, ps.shape[-1])
    ratio = (ps[:, :, kmin:nk] / np.maximum(white[None, :, kmin:nk], 1e-12)).mean(axis=1)
    z2 = d["z2"].astype(np.float64).mean(axis=1)
    z = d["z"]                                   # float16 (N, 17, 88, 88); convert one map at a time
    kurt = np.empty(len(z))
    for i in range(len(z)):
        zz = z[i].astype(np.float64)
        zz = zz[zz != 0]
        kurt[i] = (zz ** 4).mean() / (zz ** 2).mean() ** 2
    return ratio, z2, kurt, d


def fit_reference(ratio):
    mu = ratio.mean(axis=0)
    if HAVE_SKLEARN and len(ratio) > 2:
        prec = LedoitWolf(assume_centered=False).fit(ratio).precision_
    else:                                   # fall back to a diagonal reference
        prec = np.diag(1.0 / np.maximum(ratio.var(axis=0), 1e-12))
    return mu, prec


def mahalanobis(x, mu, prec):
    d = x - mu[None]
    return np.einsum("ni,ij,nj->n", d, prec, d)


def oos_mahalanobis(cal, k=10, seed=0):
    """Out-of-sample Mahalanobis for every calibration map (K-fold), so the null distribution
    is computed the same way as a test map's statistic."""
    n = len(cal)
    folds = np.array_split(np.random.default_rng(seed).permutation(n), min(k, n))
    out = np.empty(n)
    for f in folds:
        rest = np.setdiff1d(np.arange(n), f)
        mu, prec = fit_reference(cal[rest])
        out[f] = mahalanobis(cal[f], mu, prec)
    return out


def two_sided_pvalues(stat, calib):
    """Rank-based two-sided p-value against the empirical null: p = 2 min(F, 1-F). Distribution
    free, so it stays calibrated for skewed statistics where |x - median|/sigma would not."""
    order = np.sort(calib)
    n = len(order)
    lo = np.searchsorted(order, stat, side="left") / (n + 1)
    hi = (n - np.searchsorted(order, stat, side="right")) / (n + 1)
    return np.clip(2 * np.minimum(lo + 1.0 / (n + 1), hi + 1.0 / (n + 1)), 0, 1)


def pvalues(stat, calib):
    """Fraction of calibration values >= each statistic (higher statistic = more OoD)."""
    order = np.sort(calib)
    idx = np.searchsorted(order, stat, side="left")
    return (len(order) - idx + 1) / (len(order) + 1)


def ks_uniform(p):
    """KS distance of p against Uniform(0,1) and its approximate significance."""
    p = np.sort(p)
    n = len(p)
    d = max(np.max(np.arange(1, n + 1) / n - p), np.max(p - np.arange(n) / n))
    lam = (np.sqrt(n) + 0.12 + 0.11 / np.sqrt(n)) * d
    q = 2 * sum((-1) ** (k - 1) * np.exp(-2 * k * k * lam * lam) for k in range(1, 100))
    return d, min(1.0, max(0.0, q))


def selftest(seed=0):
    """Synthetic check that the calibration is correct: features drawn from a known Gaussian
    null must give uniform p-values, and a mean-shifted population must be detected."""
    rng = np.random.default_rng(seed)
    nfeat = 11
    cov = np.eye(nfeat) + 0.3 * np.triu(np.ones((nfeat, nfeat)), 1)
    cov = cov @ cov.T / nfeat
    print(f"{'n_cal':>6s} {'KS':>6s} {'p<0.05':>7s} {'p<0.01':>7s}   (targets 0.050 / 0.010)")
    for n in (200, 1000):
        X = rng.multivariate_normal(np.zeros(nfeat), cov, 2 * n)
        cal, val = np.arange(n), np.arange(n, 2 * n)
        mu, prec = fit_reference(X[cal])
        null = oos_mahalanobis(X[cal])
        pv = pvalues(mahalanobis(X[val], mu, prec), null)
        ks, _ = ks_uniform(pv)
        print(f"{n:6d} {ks:6.3f} {np.mean(pv < 0.05):7.3f} {np.mean(pv < 0.01):7.3f}")
    n = 1000
    X = rng.multivariate_normal(np.zeros(nfeat), cov, 2 * n)
    cal, val = np.arange(n), np.arange(n, 2 * n)
    mu, prec = fit_reference(X[cal])
    null = oos_mahalanobis(X[cal])
    p_in = pvalues(mahalanobis(X[val], mu, prec), null)
    fprs = np.logspace(-3, np.log10(0.05), 100)
    thr = np.quantile(p_in, fprs)
    print("\nOoD detection (mean-shifted features), challenge metric = mean TPR over FPR in [0.001, 0.05]:")
    for shift in (0.1, 0.3, 0.5, 1.0):
        Xo = rng.multivariate_normal(np.full(nfeat, shift), cov, 500)
        po = pvalues(mahalanobis(Xo, mu, prec), null)
        print(f"  shift {shift:4.1f} -> mean TPR {np.mean([(po <= t).mean() for t in thr]):.3f}")
    print("\nNote: with fewer than ~200 calibration maps the p-value grid is too coarse to reach"
          "\np < 0.05 at all, so small-sample runs will look falsely conservative.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", help="run name under fm_runs (not needed for --selftest)")
    p.add_argument("--selftest", action="store_true",
                   help="validate the calibration machinery on synthetic data and exit")
    p.add_argument("--holdout", default="latent_holdout.npz")
    p.add_argument("--test", default=None, help="latent file for the public test set")
    p.add_argument("--kmax", type=int, default=None, help="drop bins above this index")
    p.add_argument("--nband", type=int, default=12, help="log-spaced k-bands for the chi2 statistic")
    p.add_argument("--out", default=None, help="write scores here (default <run>/ood_scores.npz)")
    args = p.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.run:
        p.error("--run is required unless --selftest is given")

    run = os.path.join(C.RUNS_DIR, args.run)
    ratio_k, z2, kurt, d = map_features(os.path.join(run, args.holdout), kmax=args.kmax)
    ratio = band_average(ratio_k, args.nband)
    n = len(ratio)
    print(f"{args.run}: {n} held-out maps, {ratio_k.shape[1]} k-bins -> {ratio.shape[1]} bands, "
          f"ckpt {d['ckpt']}, {d['method']}-{d['steps']}, t_start {d['t_start']}")
    if n // 2 < 4 * ratio.shape[1]:
        print(f"  WARNING: only {n//2} calibration maps for {ratio.shape[1]} features; "
              f"the covariance estimate will be noisy")

    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    cal, val = perm[: n // 2], perm[n // 2:]

    mu, prec = fit_reference(ratio[cal])
    # statistic for every map; for calibration maps it is recomputed out-of-sample below
    chi2 = mahalanobis(ratio, mu, prec)
    chi2[cal] = oos_mahalanobis(ratio[cal])
    stats = {"chi2_ps": (chi2, "upper"), "z2": (z2, "two"), "kurt": (kurt, "two")}

    def pv_of(name, x):
        s_, kind = stats[name]
        return pvalues(x, s_[cal]) if kind == "upper" else two_sided_pvalues(x, s_[cal])

    print(f"\n{'statistic':10s} {'InD median':>11s} {'val p<0.05':>11s} {'val p<0.01':>11s} "
          f"{'KS vs uniform':>14s}")
    out = {}
    for name, (s_, _) in stats.items():
        pv = pv_of(name, s_[val])
        ks, q = ks_uniform(pv)
        out[f"score_{name}"] = s_
        print(f"{name:10s} {np.median(s_[cal]):11.3f} {np.mean(pv < 0.05):11.3f} "
              f"{np.mean(pv < 0.01):11.3f} {f'{ks:.3f} (p={q:.2f})':>14s}")
    print("  (val p<0.05 should be ~0.05 and p<0.01 ~0.01 if the null is calibrated;"
          "\n   a large KS distance means the reference does not describe held-out InD maps)")

    # Fisher combination of the three, calibrated the same way
    pv_cal = np.column_stack([pv_of(k, stats[k][0][cal]) for k in stats])
    pv_all = np.column_stack([pv_of(k, stats[k][0]) for k in stats])
    fisher_cal = -2 * np.log(pv_cal).sum(axis=1)
    fisher_all = -2 * np.log(pv_all).sum(axis=1)
    pv_f = pvalues(fisher_all[val], fisher_cal)
    ks, q = ks_uniform(pv_f)
    print(f"{'fisher':10s} {np.median(fisher_cal):11.3f} {np.mean(pv_f < 0.05):11.3f} "
          f"{np.mean(pv_f < 0.01):11.3f} {f'{ks:.3f} (p={q:.2f})':>14s}")
    out["score_fisher"] = fisher_all

    if args.test:
        tr, tz2, tkurt, td = map_features(os.path.join(run, args.test), kmax=args.kmax)
        tr = band_average(tr, args.nband)
        t_stats = {"chi2_ps": mahalanobis(tr, mu, prec), "z2": tz2, "kurt": tkurt}
        t_pv = np.column_stack([pv_of(k, t_stats[k]) for k in stats])
        t_fisher = -2 * np.log(t_pv).sum(axis=1)
        p_final = pvalues(t_fisher, fisher_cal)
        print(f"\ntest set: {len(tr)} maps; fraction below p=0.05: {np.mean(p_final < 0.05):.3f}, "
              f"p=0.01: {np.mean(p_final < 0.01):.3f}  (InD-only expectation 0.05 / 0.01)")
        out.update({"test_pvalue": p_final, "test_score": -p_final,
                    **{f"test_{k}": v for k, v in t_stats.items()}})

    dest = args.out or os.path.join(run, "ood_scores.npz")
    np.savez(dest, calib_idx=cal, val_idx=val, ref_mean=mu, **out)
    print(f"\nsaved {dest}")


if __name__ == "__main__":
    main()
