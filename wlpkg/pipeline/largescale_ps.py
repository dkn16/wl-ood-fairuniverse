"""
Large-scale power spectrum of the full map as an OoD statistic complementary to the flow latent.

    python largescale_ps.py

The flow works on 88x88 crops, so its latent PS is blind to wavelengths > 88 px and nearly blind to
44-88 px. Here: full-map (1424x176) masked 2D power of every held-out map (same noise seeds as the
latents: 2_000_000 + n) and test map, normalised so that masked white noise -> 1, binned in |k| bands
by wavelength:  >=176 px (~25 modes), 88-176 (~76), 44-88 (~300), then 22-44, 11-22, 5.5-11, 2.75-5.5,
2-2.75 px (for a pure-PS baseline with no flow at all).
Statistics (log band powers, residualised on the BNN-predicted (Om, S8) with a quadratic fit on the
calibration maps only; Mahalanobis with out-of-sample null, or per-band rank Fisher), alone and
Fisher / min-p combined with the submitted flow score; 10 calibration/validation splits.
"""
import os, time
import numpy as np
import fm_common as C
from analyze_latent_ps import fit_reference, mahalanobis, oos_mahalanobis, pvalues, two_sided_pvalues
from ps_weighting_sweep import statistic

RUN = os.path.join(C.RUNS_DIR, "fm_cond_xpred_v2")
BNN = "/pscratch/sd/d/dkn16/fair_universe_wl/bnn_ood/fullcov_saved"
WAVELENGTH_EDGES = [np.inf, 176, 88, 44, 22, 11, 5.5, 2.75, 2.0]     # px, descending


def band_matrix(shape):
    H, W = shape
    ky = np.fft.fftfreq(H)[:, None] * np.ones((1, W)); kx = np.ones((H, 1)) * np.fft.fftfreq(W)[None, :]
    k = np.hypot(kx, ky); kedges = [1.0 / w for w in WAVELENGTH_EDGES]      # ascending in k, first = 0
    M = np.zeros((H * W, len(kedges) - 1), np.float32)
    for j, (a, b) in enumerate(zip(kedges[:-1], kedges[1:])):
        sel = (k >= a) & (k < b) & (k > 0)
        M[sel.ravel(), j] = 1.0
    nmodes = M.sum(0) / 2                                                   # real field: half independent
    return M / np.maximum(M.sum(0, keepdims=True), 1), nmodes


def band_powers(get_map, N, mask, M, norm, noise_seed_base=None):
    out = np.empty((N, M.shape[1]), np.float64)
    for n in range(N):
        m = get_map(n)
        if noise_seed_base is not None:
            rng = np.random.default_rng(noise_seed_base + n)
            m = m + C.NOISE_SIGMA * rng.standard_normal(C.SHAPE, dtype=np.float32) * mask
        m = m / C.MAP_STD
        P = (np.abs(np.fft.fft2(m)) ** 2 / norm).ravel().astype(np.float32)
        out[n] = P @ M
    return out


def design(m):
    a, b = m[:, 0], m[:, 1]
    return np.column_stack([np.ones_like(a), a, b, a * a, b * b, a * b])


def main():
    t0 = time.time(); mask = C.load_mask(); M, nmodes = band_matrix(C.SHAPE); norm = float(mask.sum())
    print("bands (wavelength px): " + ", ".join(f"{a}-{b}: {n:.0f} modes" for a, b, n in zip(WAVELENGTH_EDGES[:-1], WAVELENGTH_EDGES[1:], nmodes)))
    feat_file = os.path.join(RUN, "largescale_ps_features.npz")
    if os.path.exists(feat_file):
        d = np.load(feat_file); Bh, Bt = d["Bh"], d["Bt"]
    else:
        ids = np.load(os.path.join(RUN, "latent_holdout.npz"))["map_ids"]
        flat = np.load(os.path.join(C.DATA_DIR, C.KAPPA_FILE), mmap_mode="r")
        def gh(n):
            m = np.zeros(C.SHAPE, np.float32); m[mask] = flat[ids[n, 0], ids[n, 1]]; return m
        Bh = band_powers(gh, len(ids), mask, M, norm, noise_seed_base=2_000_000)
        print(f"held-out band powers done ({time.time() - t0:.0f}s)", flush=True)
        tf = np.load(os.path.join(C.DATA_DIR, C.TEST_FILE), mmap_mode="r")
        def gt(n):
            m = np.zeros(C.SHAPE, np.float32); m[mask] = tf[n]; return m
        Bt = band_powers(gt, len(tf), mask, M, norm)
        np.savez(feat_file, Bh=Bh, Bt=Bt, nmodes=nmodes)
    print(f"features: {Bh.shape} held-out, {Bt.shape} test ({time.time() - t0:.0f}s)")
    Lh, Lt = np.log(Bh), np.log(Bt)
    print("InD mean power / white per band: " + " ".join(f"{v:.2f}" for v in Bh.mean(0)) + "\nInD scatter of log power per band: " + " ".join(f"{v:.3f}" for v in Lh.std(0)))
    mh, mt = np.load(f"{BNN}/cond_holdout_psmile.npy"), np.load(f"{BNN}/cond_test_psmile.npy")
    o = np.load(os.path.join(RUN, "ood_scores.npz"))
    F3h = {k: o[f"score_{k}"] for k in ("chi2_ps", "z2", "kurt")}; F3t = {k: o[f"test_{k}"] for k in ("chi2_ps", "z2", "kurt")}
    # ---- population diagnostic (split-free): where do test maps differ from InD, per band, after cosmology residualisation
    coef, *_ = np.linalg.lstsq(design(mh), Lh, rcond=None); Rh, Rt = Lh - design(mh) @ coef, Lt - design(mt) @ coef
    top = o["test_pvalue"] <= 0.01; rest = o["test_pvalue"] > 0.1
    se = Rh.std(0) / np.sqrt(len(Rh))
    print("\ncosmology-residualised log band power, mean shift vs InD in units of the InD per-map scatter:")
    print("   band             " + " ".join(f"{a}-{b}".rjust(9) for a, b in zip(WAVELENGTH_EDGES[:-1], WAVELENGTH_EDGES[1:])))
    for name, sel in (("flow-flagged (p<=.01)", top), ("unflagged (p>.1)", rest), ("all test", np.ones(len(Rt), bool))):
        sh = (Rt[sel].mean(0) - Rh.mean(0)) / Rh.std(0); t = (Rt[sel].mean(0) - Rh.mean(0)) / np.sqrt(se ** 2 + Rh.var(0) / sel.sum())
        print(f"   {name:22s}" + " ".join(f"{v:+9.3f}" for v in sh) + "   (|t| max " + f"{np.abs(t).max():.1f})")
    print(f"   InD scatter after residualisation / before: " + " ".join(f"{a / b:.2f}" for a, b in zip(Rh.std(0), Lh.std(0))))

    sets = {"large (>=88px)": [0, 1], "large+mid (>=44px)": [0, 1, 2], "mid only (44-88)": [2], "all 8 bands (pure PS)": list(range(8)), "small only (<44px)": list(range(3, 8))}
    names = ["cond F3 (submitted)"] + [f"{s} {r}" for s in sets for r in ("mahal", "fisher")] + \
            ["Fisher(F3, large mahal)", "Fisher(F3, large+mid mahal)", "minp(F3, large mahal)", "Fisher(F3, pure PS mahal)"]
    res = {n: [] for n in names}; N = len(Lh)
    for seed in range(10):
        perm = np.random.default_rng(seed).permutation(N); cal, val = perm[: N // 2], perm[N // 2:]
        coef, *_ = np.linalg.lstsq(design(mh[cal]), Lh[cal], rcond=None); Rh, Rt = Lh - design(mh) @ coef, Lt - design(mt) @ coef
        S = {}
        for s, cols in sets.items():
            for r in ("mahal", "fisher"):
                S[f"{s} {r}"] = statistic(r, Rh[:, cols], Rt[:, cols], cal)
        p3h = {"chi2_ps": pvalues(F3h["chi2_ps"], F3h["chi2_ps"][cal])}; p3t = {"chi2_ps": pvalues(F3t["chi2_ps"], F3h["chi2_ps"][cal])}
        for k in ("z2", "kurt"): p3h[k] = two_sided_pvalues(F3h[k], F3h[k][cal]); p3t[k] = two_sided_pvalues(F3t[k], F3h[k][cal])
        S["cond F3 (submitted)"] = (-2 * sum(np.log(v) for v in p3h.values()), -2 * sum(np.log(v) for v in p3t.values()))
        P = {k: (pvalues(v[0], v[0][cal]), pvalues(v[1], v[0][cal])) for k, v in S.items()}
        fis = lambda ks: (-2 * sum(np.log(P[k][0]) for k in ks), -2 * sum(np.log(P[k][1]) for k in ks))
        S["Fisher(F3, large mahal)"] = fis(["cond F3 (submitted)", "large (>=88px) mahal"])
        S["Fisher(F3, large+mid mahal)"] = fis(["cond F3 (submitted)", "large+mid (>=44px) mahal"])
        S["minp(F3, large mahal)"] = (-np.minimum(P["cond F3 (submitted)"][0], P["large (>=88px) mahal"][0]), -np.minimum(P["cond F3 (submitted)"][1], P["large (>=88px) mahal"][1]))
        S["Fisher(F3, pure PS mahal)"] = fis(["cond F3 (submitted)", "all 8 bands (pure PS) mahal"])
        for n in names:
            sh, st = S[n]; pc, pv, pt = pvalues(sh[cal], sh[cal]), pvalues(sh[val], sh[cal]), pvalues(st, sh[cal])
            res[n].append((np.mean(pv < .05), np.mean(pt <= np.quantile(pc, .05)), np.mean(pt <= np.quantile(pc, .01)), np.mean(pt <= np.quantile(pc, .001))))
        if seed == 0:
            f3 = P["cond F3 (submitted)"][1] <= np.quantile(pvalues(S["cond F3 (submitted)"][0][cal], S["cond F3 (submitted)"][0][cal]), .01)
            for k in ("large (>=88px) mahal", "large+mid (>=44px) mahal", "all 8 bands (pure PS) mahal"):
                fl = P[k][1] <= np.quantile(pvalues(S[k][0][cal], S[k][0][cal]), .01)
                print(f"overlap @FPR1% (split 0) F3 vs {k}: both {np.mean(f3 & fl):.3f}, F3 only {np.mean(f3 & ~fl):.3f}, {k} only {np.mean(~f3 & fl):.3f}")
    print(f"\n10 splits, mean +- std\n{'statistic':>34s} | InD val FPR@.05 | test @FPR.05  @FPR.01          @FPR.001   d vs F3 @.01")
    base = np.array(res["cond F3 (submitted)"])[:, 2]
    for n in names:
        m = np.array(res[n]); mu, sd = m.mean(0), m.std(0); d = m[:, 2] - base
        print(f"{n:>34s} |     {mu[0]:.3f}       |   {mu[1]:.3f}     {mu[2]:.3f}+-{sd[2]:.3f}    {mu[3]:.3f}     {d.mean():+.3f}+-{d.std():.3f}")


if __name__ == "__main__":
    main()
