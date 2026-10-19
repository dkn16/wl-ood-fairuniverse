"""
Final OoD score = Fisher combination of four statistics, each converted to a p-value with its
theoretical null (so every map gets its own continuous value; only the ranking matters for the ROC):

  chi2_ps  latent PS Mahalanobis (11 bands, cond x-pred flow)   p = chi2.sf(x, 11)
  z2       latent ||z||^2/n                                     p = 2 Phi(-|x - mu| / sigma)   (mu, sigma from calibration maps)
  kurt     latent kurtosis                                      p = 2 Phi(-|x - mu| / sigma)
  LS       full-map PS at wavelengths >= 88 px (2 log band powers residualised on the BNN-predicted
           cosmology), Mahalanobis                              p = chi2.sf(x, 2)
  score = -2 * sum(log p)   (higher = more OoD)

    python combine_largescale.py            # 10-split comparison of p-value modes and combinations
    python combine_largescale.py --write    # submission zip (result.json + ingestion_duration.json)

Earlier versions used empirical rank p-values (floored at 1/(n+1), which ties the extreme maps in a
combination) or rank p-values with an exponential tail extrapolation ("smooth"); both are kept for
comparison. All references (means, covariances, residualisation) come from the calibration half of
the held-out maps only.
"""
import argparse, os, json, zipfile, datetime
import numpy as np
from scipy import stats
import fm_common as C
from analyze_latent_ps import fit_reference, mahalanobis, oos_mahalanobis, pvalues, two_sided_pvalues

# Which latents: OOD_RUN = run name, OOD_SUFFIX = suffix of its score / phase-feature files (defaults: the cosmology-conditioned flow)
RUN = os.path.join(C.RUNS_DIR, os.environ.get("OOD_RUN", "fm_cond_xpred_v2"))
SUFFIX = os.environ.get("OOD_SUFFIX", "")
SCORES = os.path.join(RUN, f"ood_scores{SUFFIX}.npz")
PHASE = os.path.join(RUN, f"phase_features{SUFFIX}.npz")
LS_FEATURES = os.path.join(C.RUNS_DIR, "fm_cond_xpred_v2", "largescale_ps_features.npz")   # full-map PS: independent of the flow
BNN = "/pscratch/sd/d/dkn16/fair_universe_wl/bnn_ood/fullcov_saved"


def smooth_pvalues(stat, calib, ntail=50):
    """Upper-tail p-values: empirical (rank) inside the calibration range, exponential tail beyond."""
    c = np.sort(calib); n = len(c)
    p = 1.0 - np.searchsorted(c, stat, side="right") / (n + 1.0)
    thr = c[-ntail]; beta = np.mean(c[-ntail:] - thr) + 1e-12
    beyond = stat > c[-1]
    p[beyond] = (1.0 / (n + 1.0)) * np.exp(-(stat[beyond] - c[-1]) / beta)
    return np.clip(p, 1e-300, 1.0)


def two_sided_smooth(stat, calib):
    return np.clip(2 * np.minimum(smooth_pvalues(-stat, -calib), smooth_pvalues(stat, calib)), 1e-300, 1.0)


def design(m):
    a, b = m[:, 0], m[:, 1]
    return np.column_stack([np.ones_like(a), a, b, a * a, b * b, a * b])


def statistics(cal):
    """Raw per-map statistics (holdout, test) with out-of-sample values on the calibration maps."""
    o = np.load(SCORES)
    S = {k: (o[f"score_{k}"], o[f"test_{k}"]) for k in ("chi2_ps", "z2", "kurt")}
    d = np.load(LS_FEATURES); Lh, Lt = np.log(d["Bh"][:, :2]), np.log(d["Bt"][:, :2])
    mh, mt = np.load(f"{BNN}/cond_holdout_psmile.npy"), np.load(f"{BNN}/cond_test_psmile.npy")
    coef, *_ = np.linalg.lstsq(design(mh[cal]), Lh[cal], rcond=None); Rh, Rt = Lh - design(mh) @ coef, Lt - design(mt) @ coef
    mu, prec = fit_reference(Rh[cal]); Mh = mahalanobis(Rh, mu, prec); Mh[cal] = oos_mahalanobis(Rh[cal], k=10)
    S["LS"] = (Mh, mahalanobis(Rt, mu, prec))
    return S


def pvals(S, cal, mode):
    """Per-statistic p-values (holdout, test). mode: param | smooth | rank."""
    dof = {"chi2_ps": 11, "LS": 2}; P = {}
    for k, (h, t) in S.items():
        c = h[cal]
        if mode == "param":
            if k in dof: P[k] = (stats.chi2.sf(h, dof[k]), stats.chi2.sf(t, dof[k]))
            else: P[k] = (2 * stats.norm.sf(np.abs(h - c.mean()) / c.std()), 2 * stats.norm.sf(np.abs(t - c.mean()) / c.std()))
        else:
            up, two = (smooth_pvalues, two_sided_smooth) if mode == "smooth" else (pvalues, two_sided_pvalues)
            P[k] = (up(h, c), up(t, c)) if k in dof else (two(h, c), two(t, c))
    return {k: (np.clip(v[0], 1e-300, 1), np.clip(v[1], 1e-300, 1)) for k, v in P.items()}


def fisher(P, keys):
    return -2 * sum(np.log(P[k][0]) for k in keys), -2 * sum(np.log(P[k][1]) for k in keys)


def combos(cal, mode):
    S = statistics(cal); P = pvals(S, cal, mode)
    return {"flow only (chi2_ps, z2, kurt)": fisher(P, ["chi2_ps", "z2", "kurt"]),
            "large-scale PS only": S["LS"],
            "all four": fisher(P, ["chi2_ps", "z2", "kurt", "LS"])}


def evaluate(sh, st, cal, val):
    pc, pv, pt = pvalues(sh[cal], sh[cal]), pvalues(sh[val], sh[cal]), pvalues(st, sh[cal])
    return (np.mean(pv < .05), np.mean(pt <= np.quantile(pc, .05)), np.mean(pt <= np.quantile(pc, .01)),
            np.mean(pt <= np.quantile(pc, .002)), np.mean(pt <= np.quantile(pc, .001)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--write", action="store_true"); ap.add_argument("--nseed", type=int, default=10)
    ap.add_argument("--pmode", choices=["param", "smooth"], default="param", help="p-value mode of the written submission")
    a = ap.parse_args(); N = 2020
    modes = ["rank", "smooth", "param"]; names = list(combos(np.arange(N // 2), "param"))
    res = {(m, n): [] for m in modes for n in names}
    for seed in range(a.nseed):
        perm = np.random.default_rng(seed).permutation(N); cal, val = perm[: N // 2], perm[N // 2:]
        for m in modes:
            for n, (sh, st) in combos(cal, m).items():
                res[(m, n)].append(evaluate(sh, st, cal, val))
    print(f"{a.nseed} splits, mean +- std (p-value mode: rank = empirical, smooth = empirical + tail, param = theoretical chi2/Gaussian)")
    print(f"{'p-mode':>7s} {'score':>30s} | InD val FPR@.05 | test @FPR.05  @FPR.01         @FPR.002  @FPR.001")
    for n in names:
        for m in modes:
            r = np.array(res[(m, n)]); mu, sd = r.mean(0), r.std(0)
            print(f"{m:>7s} {n:>30s} |     {mu[0]:.3f}       |   {mu[1]:.3f}     {mu[2]:.3f}+-{sd[2]:.3f}   {mu[3]:.3f}     {mu[4]:.3f}")
    if a.write:
        perm = np.random.default_rng(0).permutation(N); cal, val = perm[: N // 2], perm[N // 2:]
        sh, st = combos(cal, a.pmode)["all four"]; pv = pvalues(sh[val], sh[cal]); pt = stats.chi2.sf(st, 8)
        score = st                                                        # Fisher statistic: continuous, higher = more OoD
        assert len(score) == 10000 and np.isfinite(score).all()
        tag = datetime.datetime.now().strftime("%y%m%d-%H%M"); name = "fisher4" if a.pmode == "param" else "fisher4emp"
        out = f"submissions/Submission_cond_xpred_raw_bnn_{name}_largescale_{tag}.zip"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("result.json", json.dumps({"ood_scores": [float(v) for v in score]}))
            z.writestr("ingestion_duration.json", json.dumps({"ingestion_duration": 0}))
        np.savez(os.path.join(RUN, f"ood_scores_{name}_largescale{SUFFIX}.npz"), calib_idx=cal, val_idx=val, holdout_stat=sh, test_stat=st,
                 test_pvalue_chi2_8=pt, test_score=score)
        print(f"\nwrote {out}: InD val FPR at matched p<.05 {np.mean(pv < .05):.3f}, p<.01 {np.mean(pv < .01):.3f}; "
              f"test with chi2_8 p<=.01 {np.mean(pt <= .01):.3f}; unique scores {len(np.unique(score))}/10000")


if __name__ == "__main__":
    main()
