"""
One-point PDF of the flow latent as an OoD statistic (generalises ||z||^2/n = 2nd moment and kurtosis = 4th moment).

    python latent_pdf.py --features      # GPU (login node is fine): histograms for held-out + test latents
    python latent_pdf.py                 # CPU: statistics, 10-split proxy scores, combinations

Per map, over the observed pixels of the 17 latent blocks (~113,000 pixels):
  raw     histogram of z                                   (amplitude + shape)
  shape   histogram of z / rms(z) of that map              (shape only: insensitive to the latent amplitude)
  sm{R}   histogram of the latent smoothed with a Gaussian of sigma = R px (R = 2, 4, 8), standardised pixel by pixel to
          unit variance for white noise under the block's mask; pixels whose kernel lies >= 90 % inside the mask
40 bins: 30 equal-probability bins of N(0,1) between -2.5 and 2.5 and 5 tail bins on each side
(|z| in 2.5-3, 3-3.5, 3.5-4, 4-5, > 5). Feature = sqrt(count + 3/8) (variance-stabilised), Mahalanobis with
Ledoit-Wolf covariance, out-of-sample on the calibration maps.
"""
import argparse, os, time
import numpy as np
from scipy import stats
import fm_common as C
import combine_largescale as CL

FEATS = os.path.join(CL.RUN, f"pdf_features{CL.SUFFIX}.npz")
SCALES = (2, 4, 8)


def edges():
    c = stats.norm.ppf(np.linspace(stats.norm.cdf(-2.5), stats.norm.cdf(2.5), 31))
    return np.concatenate([[-5, -4, -3.5, -3], c, [3, 3.5, 4, 5]])          # 39 inner edges -> 40 bins


def compute(zfile, batch_maps=32):
    import torch, torch.nn.functional as F
    d = np.load(zfile); z = d["z"]; grid = d["grid"]; N, G = z.shape[:2]
    mask = C.load_mask(); mb = torch.from_numpy(np.stack([mask[r:r + C.BLOCK, c:c + C.BLOCK] for r, c in grid]).astype(np.float32)).cuda()   # (G, H, W)
    e = torch.from_numpy(edges().astype(np.float32)).cuda(); nb = len(e) + 1
    kern = {}
    for R in SCALES:
        x = torch.arange(-3 * R, 3 * R + 1, dtype=torch.float32, device="cuda"); k = torch.exp(-0.5 * (x / R) ** 2); kern[R] = k / k.sum()
    def smooth(a, k):                                                       # a: (B, H, W), separable Gaussian, zero padding
        a = a[:, None]; p = len(k) // 2
        a = F.conv2d(a, k.view(1, 1, 1, -1), padding=(0, p)); a = F.conv2d(a, k.view(1, 1, -1, 1), padding=(p, 0)); return a[:, 0]
    w1 = {R: smooth(mb, kern[R]) for R in SCALES}                            # kernel weight inside the mask
    w2 = {R: smooth(mb, kern[R] ** 2 / (kern[R] ** 2).sum()) * ((kern[R] ** 2).sum() ** 2) for R in SCALES}   # sum of k^2 over observed pixels (2D)
    keys = ["raw", "shape"] + [f"sm{R}" for R in SCALES]; out = {k: np.empty((N, nb)) for k in keys}; mom = np.empty((N, 3))
    def hist(v, idx, n):                                                     # v: values, idx: map index of each value
        b = torch.bucketize(v, e); return torch.bincount(idx * nb + b, minlength=n * nb).view(n, nb).double().cpu().numpy()
    valid = mb > 0.5
    for s in range(0, N, batch_maps):
        x = torch.from_numpy(z[s:s + batch_maps].astype(np.float32)).cuda(); n = len(x)                # (n, G, H, W)
        sel = valid[None].expand(n, -1, -1, -1); idx = torch.arange(n, device="cuda")[:, None, None, None].expand_as(x)[sel]; v = x[sel]
        out["raw"][s:s + n] = hist(v, idx, n)
        cnt = torch.bincount(idx, minlength=n).float(); m2 = torch.bincount(idx, weights=v ** 2, minlength=n) / cnt
        m3 = torch.bincount(idx, weights=v ** 3, minlength=n) / cnt; m4 = torch.bincount(idx, weights=v ** 4, minlength=n) / cnt
        mom[s:s + n] = torch.stack([m2, m3 / m2 ** 1.5, m4 / m2 ** 2], 1).double().cpu().numpy()
        out["shape"][s:s + n] = hist(v / torch.sqrt(m2)[idx], idx, n)
        for R in SCALES:
            sm = smooth((x * mb[None]).reshape(-1, C.BLOCK, C.BLOCK), kern[R]).view(n, G, C.BLOCK, C.BLOCK) / torch.sqrt(w2[R].clamp(min=1e-12))[None]
            ok = (valid & (w1[R] >= 0.9))[None].expand(n, -1, -1, -1)
            out[f"sm{R}"][s:s + n] = hist(sm[ok], torch.arange(n, device="cuda")[:, None, None, None].expand_as(sm)[ok], n)
    return out, mom


def features():
    t0 = time.time()
    h, mh = compute(os.path.join(CL.RUN, os.environ.get("OOD_HOLDOUT", "latent_holdout.npz"))); print(f"held-out done ({time.time() - t0:.0f}s)", flush=True)
    t, mt = compute(os.path.join(CL.RUN, os.environ.get("OOD_TEST", "latent_test.npz")))
    np.savez(FEATS, **{f"h_{k}": v for k, v in h.items()}, **{f"t_{k}": v for k, v in t.items()}, h_mom=mh, t_mom=mt, edges=edges())
    print(f"saved {FEATS} ({time.time() - t0:.0f}s); pixels per map: raw {h['raw'][0].sum():.0f}, " + ", ".join(f"sm{R} {h[f'sm{R}'][0].sum():.0f}" for R in SCALES))
    print("InD mean moments (z2, skewness, kurtosis):", mh.mean(0).round(4), "| smoothed-field variance (InD, from histogram not available); InD raw tail fractions |z|>3:",
          f"{(h['raw'][:, :4].sum(1) + h['raw'][:, -4:].sum(1)).mean() / h['raw'][0].sum():.5f} (Gaussian 0.00270)")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--features", action="store_true"); ap.add_argument("--nseed", type=int, default=10)
    a = ap.parse_args()
    if a.features:
        return features()
    import sys
    import ablation_stats as A, latent_scattering as LS
    from ps_weighting_sweep import statistic
    d = np.load(FEATS); f = lambda k, c: np.sqrt(d[f"{k}_{c}"] + 0.375)
    sets = {"PDF raw (40)": ["raw"], "PDF shape (40)": ["shape"], "PDF smoothed 2 px": ["sm2"], "PDF smoothed 4 px": ["sm4"], "PDF smoothed 8 px": ["sm8"],
            "PDF raw + smoothed 2,4,8 (160)": ["raw", "sm2", "sm4", "sm8"]}
    Fh = {n: np.column_stack([f("h", c) for c in cs]) for n, cs in sets.items()}; Ft = {n: np.column_stack([f("t", c) for c in cs]) for n, cs in sets.items()}
    central = slice(5, 35)
    Fh["PDF raw, central 30 bins"] = f("h", "raw")[:, central]; Ft["PDF raw, central 30 bins"] = f("t", "raw")[:, central]
    Fh["PDF raw, 10 tail bins"] = np.column_stack([f("h", "raw")[:, :5], f("h", "raw")[:, 35:]]); Ft["PDF raw, 10 tail bins"] = np.column_stack([f("t", "raw")[:, :5], f("t", "raw")[:, 35:]])
    Sh, St = LS.feature_sets(176, 7); GRID = A.GRID
    def proxy(sh, st, val):
        fl = np.array([(st > t).mean() for t in np.quantile(sh[val], 1 - GRID)]); return (fl.mean() - GRID.mean() * 0.5) / 0.5
    top2 = lambda L: np.sort(L, 1)[:, -2:].sum(1) + 1e-6 * L.sum(1)
    def lp(sh, st, cal):
        return -np.log(np.clip(CL.smooth_pvalues(sh, sh[cal]), 1e-300, 1)), -np.log(np.clip(CL.smooth_pvalues(st, sh[cal]), 1e-300, 1))
    res = {}; new = {}
    for seed in range(a.nseed):
        perm = np.random.default_rng(seed).permutation(2020); cal, val = perm[:1010], perm[1010:]
        P = A.pvalues_all(cal); c = {k: (-np.log(P[k][0]), -np.log(P[k][1])) for k in A.KEYS}
        c["scat"] = lp(*statistic("mahal", Sh["s2ratio_iso"], St["s2ratio_iso"], cal), cal); K6 = A.KEYS + ["scat"]
        def sc(keys, extra=None):
            Lh = [c[k][0] for k in keys] + ([extra[0]] if extra else []); Lt = [c[k][1] for k in keys] + ([extra[1]] if extra else [])
            return proxy(top2(np.column_stack(Lh)), top2(np.column_stack(Lt)), val)
        res.setdefault("six statistics (current candidate)", []).append(sc(K6))
        for k in ("z2", "kurt"):
            res.setdefault(f"{k} alone", []).append(proxy(c[k][0], c[k][1], val))
        res.setdefault("z2 + kurt (two-smallest-p = Fisher of 2)", []).append(sc(["z2", "kurt"]))
        for n in Fh:
            sh, st = statistic("mahal", Fh[n], Ft[n], cal); e = lp(sh, st, cal)
            res.setdefault(f"{n}, alone", []).append(proxy(sh, st, val))
            res.setdefault(f"   6 with {n} replacing z2", []).append(sc([k for k in K6 if k != "z2"], e))
            res.setdefault(f"   6 with {n} replacing z2 and kurt", []).append(sc([k for k in K6 if k not in ("z2", "kurt")], e))
            res.setdefault(f"   6 with {n} replacing kurt", []).append(sc([k for k in K6 if k != "kurt"], e))
            res.setdefault(f"   7 = 6 + {n}", []).append(sc(K6, e))
            if seed == 0:
                Lh = np.column_stack([c[k][0] for k in K6]); Lt = np.column_stack([c[k][1] for k in K6]); b = top2(Lt) > np.quantile(top2(Lh)[val], .99); q = st > np.quantile(sh[val], .99)
                new[n] = (q.mean(), np.mean(q & ~b))
    base = np.array(res["six statistics (current candidate)"])
    print(f"predicted score (leaderboard-calibrated proxy), two-smallest-p rule, {a.nseed} splits; d = paired difference vs the six statistics\n")
    for n, r in res.items():
        r = np.array(r); dd = r - base
        print(f"{n:>62s}  {r.mean():.3f} +- {r.std():.3f}   d {dd.mean():+.3f} +- {dd.std():.3f}")
    print("\nflagged at FPR 1% (split 0), and of those new relative to the six: " + "; ".join(f"{k}: {v[0]:.3f} / {v[1]:.3f}" for k, v in new.items()))


if __name__ == "__main__":
    main()
