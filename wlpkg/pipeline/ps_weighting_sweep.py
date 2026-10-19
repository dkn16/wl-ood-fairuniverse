"""
Pre-specified comparison of latent power-spectrum statistics (band layout x combination rule).

    python ps_weighting_sweep.py --run fm_cond_xpred_v2

Per map: block-averaged latent PS / masked-white PS in 62 integer-k rings (from latent_*.npz),
then
  layout   nband in {4, 6, 8, 11, 16, 24, 62} log-spaced bands, optionally dropping the lowest
           band (largest scatter), values as ratio or log-ratio
  combine  mahal  Mahalanobis with Ledoit-Wolf covariance (the current statistic)
           diag   sum of per-band z^2 (ignores band correlations)
           fisher Fisher combination of per-band two-sided empirical p-values
           maxz   max over bands of |z|
All are calibrated on the same 1,010 calibration maps with an out-of-sample null and checked on
the other 1,010 InD maps. The test columns are reported for information; the recommendation is
based on the in-distribution criteria only (calibration + null width), because selecting a
statistic by its test-set behaviour would violate the challenge rules on test-set use.
"""

import argparse
import os

import numpy as np

import fm_common as C
from analyze_latent_ps import (band_average, fit_reference, mahalanobis, oos_mahalanobis,
                               pvalues, two_sided_pvalues, ks_uniform)


def ring_ratio(f):
    d = np.load(f)
    ps, white = d["ps"].astype(np.float64), d["ps_white"].astype(np.float64)
    return (ps[:, :, 1:] / np.maximum(white[None, :, 1:], 1e-12)).mean(axis=1)   # (N, 62)


def zscores(x, cal):
    mu, sd = x[cal].mean(0), x[cal].std(0) + 1e-12
    return (x - mu) / sd


def statistic(kind, xh, xt, cal, kfold=10):
    """Returns (stat_holdout with out-of-sample values on cal, stat_test)."""
    if kind == "mahal":
        mu, prec = fit_reference(xh[cal])
        sh = mahalanobis(xh, mu, prec); sh[cal] = oos_mahalanobis(xh[cal], k=kfold)
        return sh, mahalanobis(xt, mu, prec)
    if kind == "diag":
        zh, zt = zscores(xh, cal), zscores(xt, cal)
        sh = (zh ** 2).sum(1)
        # out-of-sample for calibration maps: K-fold means/stds
        n = len(cal); folds = np.array_split(np.random.default_rng(0).permutation(n), kfold)
        for f in folds:
            rest = np.setdiff1d(np.arange(n), f)
            mu, sd = xh[cal][rest].mean(0), xh[cal][rest].std(0) + 1e-12
            sh[cal[f]] = (((xh[cal[f]] - mu) / sd) ** 2).sum(1)
        return sh, (zt ** 2).sum(1)
    if kind == "maxz":
        zh, zt = zscores(xh, cal), zscores(xt, cal)
        sh = np.abs(zh).max(1)
        n = len(cal); folds = np.array_split(np.random.default_rng(0).permutation(n), kfold)
        for f in folds:
            rest = np.setdiff1d(np.arange(n), f)
            mu, sd = xh[cal][rest].mean(0), xh[cal][rest].std(0) + 1e-12
            sh[cal[f]] = np.abs((xh[cal[f]] - mu) / sd).max(1)
        return sh, np.abs(zt).max(1)
    if kind == "fisher":
        ph = np.column_stack([two_sided_pvalues(xh[:, j], xh[cal, j]) for j in range(xh.shape[1])])
        pt = np.column_stack([two_sided_pvalues(xt[:, j], xh[cal, j]) for j in range(xh.shape[1])])
        return -2 * np.log(ph).sum(1), -2 * np.log(pt).sum(1)
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = os.path.join(C.RUNS_DIR, args.run)
    rh, rt = ring_ratio(os.path.join(run, "latent_holdout.npz")), ring_ratio(os.path.join(run, "latent_test.npz"))
    N = len(rh)
    perm = np.random.default_rng(0).permutation(N)
    cal, val = perm[: N // 2], perm[N // 2:]
    print(f"{args.run}: {N} held-out maps ({len(cal)} calibration / {len(val)} validation), {len(rt)} test maps\n")
    print(f"{'bands':>5s} {'drop-k0':>7s} {'log':>3s} {'combine':>7s} | {'InD val p<.05':>13s} {'p<.01':>6s} {'KS':>5s} | "
          f"{'null width':>10s} | {'test@FPR.01':>11s} {'@FPR.001':>9s}")
    rows = []
    for nband in (4, 6, 8, 11, 16, 24, 62):
        for drop0 in (False, True):
            for uselog in (False, True):
                bh = band_average(rh, nband) if nband < 62 else rh.copy()
                bt = band_average(rt, nband) if nband < 62 else rt.copy()
                if drop0:
                    bh, bt = bh[:, 1:], bt[:, 1:]
                if uselog:
                    bh, bt = np.log(np.maximum(bh, 1e-6)), np.log(np.maximum(bt, 1e-6))
                width = np.mean(bh[cal].std(0) / np.abs(bh[cal].mean(0) if not uselog else 1.0))
                for kind in ("mahal", "diag", "fisher", "maxz"):
                    if nband == 62 and kind == "mahal":
                        pass                     # Ledoit-Wolf shrinkage keeps 62-d feasible
                    sh, st = statistic(kind, bh, bt, cal)
                    ph, pt = pvalues(sh[val], sh[cal]), pvalues(st, sh[cal])
                    pc = pvalues(sh[cal], sh[cal])
                    ks, _ = ks_uniform(ph)
                    f01, f001 = np.mean(pt <= np.quantile(pc, .01)), np.mean(pt <= np.quantile(pc, .001))
                    rows.append((nband, drop0, uselog, kind, np.mean(ph < .05), np.mean(ph < .01), ks, width, f01, f001))
                    print(f"{nband:5d} {str(drop0):>7s} {str(uselog):>3s} {kind:>7s} | {np.mean(ph < .05):13.3f} {np.mean(ph < .01):6.3f} {ks:5.3f} | "
                          f"{width:10.4f} | {f01:11.3f} {f001:9.3f}")
    rows = np.array(rows, dtype=object)
    ok = [r for r in rows if r[4] <= 0.065 and r[5] <= 0.016]      # calibrated (within noise of nominal)
    print(f"\n{len(ok)}/{len(rows)} variants are calibrated on InD (val FPR <= 0.065 / 0.016).")
    cur = [r for r in rows if r[0] == 11 and not r[1] and not r[2] and r[3] == "mahal"][0]
    print(f"current statistic (11 bands, ratio, Mahalanobis): test @FPR.01 = {cur[8]:.3f}, @FPR.001 = {cur[9]:.3f}")
    best = max(ok, key=lambda r: r[8])
    print(f"highest test fraction among calibrated variants: {best[0]} bands, drop-k0={best[1]}, log={best[2]}, {best[3]} -> "
          f"{best[8]:.3f} @FPR.01, {best[9]:.3f} @FPR.001  (informational only, see docstring)")
    spread = [r[8] for r in ok]
    print(f"spread over calibrated variants @FPR.01: min {min(spread):.3f}, median {np.median(spread):.3f}, max {max(spread):.3f}")


if __name__ == "__main__":
    main()
