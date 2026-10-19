"""
Phase-only statistics of the flow latent (complementary to the amplitude statistics PS / ||z||^2 / kurtosis).

    python latent_phase.py --run fm_cond_xpred_v2

Per block: F = FFT(z) (z is zero outside the mask), unit phasors U = F/|F|. Per map (averaged over the 17 blocks):
  uniform   phase uniformity: mean resultant length of exp(i phi) and exp(2 i phi) over the half-plane modes,
            in 3 |k| bands (1-8, 8-22, 22-44)                                              -> 6 features
  coherence phase-difference coherence between neighbouring modes, C = <U(k + dk) conj U(k)> for dk = x, y,
            real and imaginary part, 3 |k| bands (non-zero even for white noise because the mask couples
            neighbouring modes; identical mask for all maps, so calibrated on InD)          -> 12 features
  pofield   phase-only field w = IFFT(U x band filter), normalised to unit variance: skewness (integrated
            phase bispectrum) and excess kurtosis (integrated phase trispectrum), for the 3 bands and for
            all modes                                                                       -> 8 features
All statistics are insensitive to the amplitude of any mode by construction. Calibration as everywhere:
Mahalanobis (Ledoit-Wolf, out-of-sample on the calibration maps) or Fisher of per-feature rank p-values;
10 random calibration/validation splits; combination with the current best score (Fisher of chi2_ps, z2,
kurt, large-scale PS with theoretical p-values).
"""
import argparse, os, time
import numpy as np
from scipy import stats
import fm_common as C
from analyze_latent_ps import pvalues
from ps_weighting_sweep import statistic
import combine_largescale as CL

H = W = C.BLOCK
BANDS = [(1, 8), (8, 22), (22, 44)]


def kgrid():
    ky = (np.fft.fftfreq(H) * H)[:, None] * np.ones((1, W)); kx = np.ones((H, 1)) * (np.fft.fftfreq(W) * W)[None, :]
    return kx, ky, np.hypot(kx, ky)


def features(zfile, chunk=100, workers=8):
    import scipy.fft as sfft
    z = np.load(zfile)["z"]; N, G = z.shape[:2]
    kx, ky, k = kgrid(); half = (ky > 0) | ((ky == 0) & (kx > 0))
    bsel = [((k >= a) & (k < b)) for a, b in BANDS]; allsel = (k >= 1) & (k <= 44)
    Wh = np.stack([(b & half).ravel() / (b & half).sum() for b in bsel], 1).astype(np.complex64)      # (HW, 3) band means, half plane
    Wb = np.stack([b.ravel() / b.sum() for b in bsel], 1).astype(np.complex64)                        # (HW, 3) band means, all modes
    filt = np.stack([b for b in bsel + [allsel]]).astype(np.float32)                                  # (4, H, W)
    uni = np.empty((N, 6)); coh = np.empty((N, 12)); pof = np.empty((N, 8))
    for s in range(0, N, chunk):
        zz = z[s:s + chunk].astype(np.float32); n = len(zz)
        F = sfft.fft2(zz, axes=(-2, -1), workers=workers)                                             # complex64
        U = F / np.maximum(np.abs(F), 1e-20)
        Uf = U.reshape(n, G, -1)
        u1, u2 = np.abs(Uf @ Wh), np.abs((Uf * Uf) @ Wh)                                              # (n, G, 3)
        u = np.stack([u1, u2], -1).reshape(n, G, 6)                                                   # band-major: R1, R2
        c = []
        for ax in (-1, -2):                                                                           # neighbour along kx, ky
            d = (np.roll(U, -1, axis=ax) * np.conj(U)).reshape(n, G, -1) @ Wb                         # (n, G, 3)
            c += [d.real, d.imag]
        c = np.concatenate(c, -1)                                                                     # (n, G, 12)
        p = []
        for j in range(4):
            w = sfft.ifft2(U * filt[j], axes=(-2, -1), workers=workers).real
            w = w / w.std(axis=(-2, -1), keepdims=True)
            w2 = w * w
            p += [(w2 * w).mean(axis=(-2, -1)), (w2 * w2).mean(axis=(-2, -1)) - 3.0]
        uni[s:s + n] = u.mean(1); coh[s:s + n] = c.mean(1); pof[s:s + n] = np.stack(p, -1).mean(1)
        if s % 1000 == 0:
            print(f"  {s + n}/{N}", flush=True)
    return uni, coh, pof


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default=os.environ.get("OOD_RUN", "fm_cond_xpred_v2")); ap.add_argument("--nseed", type=int, default=10)
    ap.add_argument("--holdout", default="latent_holdout.npz"); ap.add_argument("--test", default="latent_test.npz")
    ap.add_argument("--features_only", action="store_true", help="only compute and cache the phase features")
    a = ap.parse_args(); run = os.path.join(C.RUNS_DIR, a.run); t0 = time.time()
    ff = CL.PHASE
    if os.path.exists(ff):
        d = np.load(ff); Fh = {k: d[f"h_{k}"] for k in ("uniform", "coherence", "pofield")}; Ft = {k: d[f"t_{k}"] for k in Fh}
    else:
        uh, ch, ph = features(os.path.join(run, a.holdout)); print(f"held-out done ({time.time() - t0:.0f}s)", flush=True)
        ut, ct, pt = features(os.path.join(run, a.test))
        Fh, Ft = {"uniform": uh, "coherence": ch, "pofield": ph}, {"uniform": ut, "coherence": ct, "pofield": pt}
        np.savez(ff, **{f"h_{k}": v for k, v in Fh.items()}, **{f"t_{k}": v for k, v in Ft.items()})
    print(f"{a.run}: phase features for {len(Fh['uniform'])} held-out + {len(Ft['uniform'])} test maps ({time.time() - t0:.0f}s)")
    if a.features_only:
        return
    o = np.load(CL.SCORES); flagged = o["test_pvalue"] <= 0.01; rest = o["test_pvalue"] > 0.1
    print("\npopulation check: mean shift vs InD in units of the InD per-map scatter (max |shift| over features; |t| of the mean)")
    for k in Fh:
        sd = Fh[k].std(0)
        for name, sel in (("flow-flagged (p<=.01)", flagged), ("unflagged (p>.1)", rest)):
            sh = (Ft[k][sel].mean(0) - Fh[k].mean(0)) / sd; t = sh / np.sqrt(1 / len(Fh[k]) + 1 / sel.sum())
            print(f"  {k:10s} {name:22s} max |shift| {np.abs(sh).max():.3f} sigma (|t| max {np.abs(t).max():.1f}); "
                  f"per-map scatter ratio test/InD {np.median(Ft[k][sel].std(0) / sd):.2f}")
    sets = {"uniform": ["uniform"], "coherence": ["coherence"], "pofield": ["pofield"], "all phase": ["uniform", "coherence", "pofield"]}
    names = ["current best (4 stats)"] + [f"{s} {r}" for s in sets for r in ("mahal", "fisher")] + [f"best + {s} mahal" for s in sets]
    res = {n: [] for n in names}; N = len(Fh["uniform"]); ov = None
    for seed in range(a.nseed):
        perm = np.random.default_rng(seed).permutation(N); cal, val = perm[: N // 2], perm[N // 2:]
        S4 = CL.statistics(cal); P4 = CL.pvals(S4, cal, "param"); best = CL.fisher(P4, ["chi2_ps", "z2", "kurt", "LS"])
        S = {"current best (4 stats)": best}
        for s, keys in sets.items():
            Xh, Xt = np.column_stack([Fh[k] for k in keys]), np.column_stack([Ft[k] for k in keys])
            for r in ("mahal", "fisher"):
                S[f"{s} {r}"] = statistic(r, Xh, Xt, cal)
            mh, mt = S[f"{s} mahal"]; dof = Xh.shape[1]
            ph, pt = np.clip(stats.chi2.sf(mh, dof), 1e-300, 1), np.clip(stats.chi2.sf(mt, dof), 1e-300, 1)
            S[f"best + {s} mahal"] = (best[0] - 2 * np.log(ph), best[1] - 2 * np.log(pt))
        fl = {}
        for n in names:
            sh, st = S[n]; pc, pv, pt = pvalues(sh[cal], sh[cal]), pvalues(sh[val], sh[cal]), pvalues(st, sh[cal])
            res[n].append((np.mean(pv < .05), np.mean(pt <= np.quantile(pc, .05)), np.mean(pt <= np.quantile(pc, .01)), np.mean(pt <= np.quantile(pc, .001))))
            fl[n] = pt <= np.quantile(pc, .01)
        if seed == 0:
            b, q = fl["current best (4 stats)"], fl["all phase mahal"]; ov = (np.mean(b & q), np.mean(b & ~q), np.mean(~b & q))
    print(f"\noverlap @FPR1% (split 0): best & phase {ov[0]:.3f}, best only {ov[1]:.3f}, phase only {ov[2]:.3f}")
    print(f"\n{a.nseed} splits, mean +- std\n{'statistic':>26s} | InD val FPR@.05 | test @FPR.05  @FPR.01         @FPR.001   d vs best @.01")
    base = np.array(res["current best (4 stats)"])[:, 2]
    for n in names:
        m = np.array(res[n]); mu, sd = m.mean(0), m.std(0); d = m[:, 2] - base
        print(f"{n:>26s} |     {mu[0]:.3f}       |   {mu[1]:.3f}     {mu[2]:.3f}+-{sd[2]:.3f}   {mu[3]:.3f}     {d.mean():+.3f}+-{d.std():.3f}")


if __name__ == "__main__":
    main()
