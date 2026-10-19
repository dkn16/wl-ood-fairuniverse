"""
The OoD score (default WL_STATS=final: the eleven with the clean flow's ||z||^2/n in place of the noisy one, + the split-information
statistic SI; earlier versions: nine / ten / eleven / eleven_c): statistics each calibrated on the null set (features of the 2,020 held-out simulated maps, processed by this
same pipeline), empirical p-values with an exponential tail, Fisher combination (sum of -log p). Per map, no test-set information.

  statistic                                   null model                                              p-value
  latent PS (nuisance flow)                   Ledoit-Wolf Mahalanobis, 11 bands                       upper tail
  ||z||^2/n (nuisance flow)                   quadratic fit in the 4 DenseNet-predicted parameters,   two-sided on the residual
  ||z||^2/n (cosmology-only flow)                 fitted on the null maps; residual
  latent PDF, phase, scattering (nuisance)    Ledoit-Wolf Mahalanobis                                 upper tail
  large-scale map PS (2 bands)                quadratic fit in the BNN-predicted (Om, S8); Mahalanobis of the residuals
  DenseNet predicted covariance (10)          quadratic fit in the seed-0 prediction; standardised residuals; Mahalanobis
  BNN ensemble epistemic                      quadratic fit in the BNN-predicted (Om, S8); standardised residual, upper tail
  large/small-scale coupling slope (tenth)   quadratic fit in the 4 DenseNet-predicted parameters; standardised residual, two-sided

Null maps get out-of-sample values of their own statistics (10-fold for the Mahalanobis distances), so the calibration is honest.
Enlarged null (null/features.npz with a 'clean' flag): the 2,020 clean held-out maps give the empirical p-values, and all maps
(+ 4,444 random training-realisation maps, 236 nuisance settings) give the parameter fits and covariances (roles()).
The covariates of the null maps are the seed-0 DenseNet prediction (seeds 1-3 trained on those skies), those of scored maps the
4-seed ensemble, as in the research pipeline.

    python score.py --null <null features.npz> --features <features.npz> --out result.json
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
os.environ.setdefault("FM_DATA_DIR", str(ROOT / "data")); os.environ.setdefault("FM_RUNS_DIR", str(ROOT / "models"))
sys.path.insert(0, str(HERE))
from combine_largescale import smooth_pvalues, two_sided_smooth
from ps_weighting_sweep import statistic

NINE = ["B:PS", "B:z2", "B:phase", "B:scat", "B:pdf", "LS", "A:z2", "ens_epi", "cov0"]
TEN = NINE + ["coupling"]                     # + the large-scale / small-scale coupling slope (7 Oct: leaderboard 0.7256 -> 0.7311)
ELEVEN = TEN + ["edge"]                       # + the mask-edge statistic (8 Oct: recovers mask-correlated patterns on the synthetic benchmark)
ELEVEN_C = [k if k != "B:z2" else "C:z2" for k in ELEVEN]   # clean-signal flow's ||z||^2/n replacing the noisy flow's (9 Oct: LB 0.7334 -> 0.7358)
FINAL = ELEVEN_C + ["SI"]                     # + the low-/high-pass split-information statistic (9 Oct: LB +0.0013 as a twelfth on the eleven)
FINAL_C = [{"B:PS": "C:PS", "B:pdf": "C:pdf"}.get(k, k) for k in FINAL]   # clean-flow latent PS and PDF replacing the nuisance flow's (10 Oct: benchmark +0.0019)
STATS = {"nine": NINE, "ten": TEN, "eleven": ELEVEN, "eleven_c": ELEVEN_C, "final": FINAL, "final_c": FINAL_C, "final_u": FINAL_C + ["U:z2"], "final_cu": FINAL_C + ["U:z2", "B:pdf"], "final_d": [k if k != "A:z2" else "D:z2" for k in FINAL_C]}[os.environ.get("WL_STATS", "final_c")]
U_NULL = ROOT / "null" / "u_null.npz"         # U_z2 of the 2,020 clean null maps (the unconditional flow's ||z||^2/n; its fit uses the clean maps only)
SI_NULL = ROOT / "null" / "si_null.npz"       # SI + pred0 of the 4,444 fold-0 extension maps (unseen by the split regressors and by DenseNet seed 0)


def neglogp(sh, st, cal, two_sided=False):
    f = two_sided_smooth if two_sided else smooth_pvalues
    return -np.log(np.clip(f(sh, sh[cal]), 1e-300, 1)), -np.log(np.clip(f(st, sh[cal]), 1e-300, 1))


AMP_ORDER = int(os.environ.get("WL_AMP_ORDER", "3"))   # polynomial order of the parameter fit of the amplitude statistics (||z||^2/n);
# 11 Oct: order 3 chosen on the null alone (10-fold CV residual scatter -3 to -5 % vs quadratic, one-standard-error rule; benchmark
# -0.0005, proxy +0.0055 +- 0.0018 on final_c). Every other fitted statistic keeps the quadratic (its CV scatter is flat, or unstable).
U_ORDER = int(os.environ.get("WL_U_ORDER", str(AMP_ORDER)))   # fit order of U:z2 (final_cu: 4, the null's cross-validated minimum for the clean unconditional flow)


def design(m, mu, sd, order=2):
    import itertools
    m = (m - mu) / sd; cols = [np.ones(len(m))]
    for o in range(1, order + 1):
        cols += [np.prod(m[:, list(c)], axis=1) for c in itertools.combinations_with_replacement(range(m.shape[1]), o)]
    return np.column_stack(cols)


def resid(yh, yt, ph, pt, cal, standardise, fit=None, order=2):
    """Polynomial (default quadratic) fit of y on the covariates p over the fit maps (default: the calibration maps); residuals
    (standardised per column over the fit maps if asked). For order > 2 the covariates are clipped to the fit maps' range (guard
    against polynomial extrapolation)."""
    fit = cal if fit is None else fit
    if order > 2:
        lo, hi = ph[fit].min(0), ph[fit].max(0); ph, pt = np.clip(ph, lo, hi), np.clip(pt, lo, hi)
    mu, sd = ph[fit].mean(0), ph[fit].std(0); Xh, Xt = design(ph, mu, sd, order), design(pt, mu, sd, order)
    yh, yt = yh.reshape(len(yh), -1), yt.reshape(len(yt), -1); coef, *_ = np.linalg.lstsq(Xh[fit], yh[fit], rcond=None)
    rh, rt = yh - Xh @ coef, yt - Xt @ coef
    if standardise:
        s = rh[fit].std(0) + 1e-300; rh, rt = rh / s, rt / s
    return rh, rt


def mahal(xh, xt, cal, fit=None):
    """Ledoit-Wolf Mahalanobis. fit None: reference from the calibration maps, with 10-fold out-of-sample values for them
    (the research pipeline). fit given (the enlarged null): reference from the fit maps, every map evaluated against it."""
    if fit is None:
        return statistic("mahal", xh, xt, cal)
    from analyze_latent_ps import fit_reference, mahalanobis
    mu, prec = fit_reference(xh[fit].reshape(len(fit), -1)); return mahalanobis(xh.reshape(len(xh), -1), mu, prec), mahalanobis(xt.reshape(len(xt), -1), mu, prec)


def roles(Fn, cal=None):
    """Calibration maps (empirical p-values) and fit maps (parameter fits, covariances). With a 'clean' flag in the null tables
    (the enlarged null: clean held-out maps + random training-realisation maps), the p-values come from the clean maps and the
    fits from all maps; without it, both from the calibration maps."""
    N = len(Fn["B_z2"])
    if "clean" in Fn:
        clean = np.flatnonzero(Fn["clean"]); cal = clean if cal is None else np.intersect1d(cal, clean); fit = np.union1d(cal, np.flatnonzero(~Fn["clean"]))
        return cal, fit
    return (np.arange(N) if cal is None else cal), None


def columns(Fn, Fx, cal=None):
    """-log p of the nine statistics for the null maps (out of sample) and the scored maps."""
    cal, fit = roles(Fn, cal); c = {}
    for key, name in (("B_ps", "B:PS"), ("B_phase", "B:phase"), ("B_scat", "B:scat"), ("B_pdf", "B:pdf")):
        c[name] = neglogp(*mahal(Fn[key], Fx[key], cal, fit), cal)
    pn, px = Fn["cond_dn0"].astype(float), Fx["cond_dn4ens"].astype(float)
    for key, name in (("B_z2", "B:z2"), ("A_z2", "A:z2")):
        rh, rt = resid(Fn[key], Fx[key], pn, px, cal, False, fit, AMP_ORDER); c[name] = neglogp(rh[:, 0], rt[:, 0], cal, two_sided=True)
    bn, bx = Fn["cond_bnn"].astype(float), Fx["cond_bnn"].astype(float)
    rh, rt = resid(Fn["LS"], Fx["LS"], bn, bx, cal, False, fit); c["LS"] = neglogp(*mahal(rh, rt, cal, fit), cal)
    rh, rt = resid(Fn["cov0"], Fx["cov0"], Fn["pred0"], Fx["pred0"], cal, True, fit); c["cov0"] = neglogp(*mahal(rh, rt, cal, fit), cal)
    rh, rt = resid(Fn["bnn_epi"], Fx["bnn_epi"], bn, bx, cal, True, fit); c["ens_epi"] = neglogp(rh[:, 0], rt[:, 0], cal)
    if "B_coupling" in Fn and "B_coupling" in Fx:
        rh, rt = resid(Fn["B_coupling"], Fx["B_coupling"], pn, px, cal, True, fit); c["coupling"] = neglogp(rh[:, 0], rt[:, 0], cal, two_sided=True)
    if "B_edge" in Fn and "B_edge" in Fx:
        rh, rt = resid(Fn["B_edge"], Fx["B_edge"], pn, px, cal, True, fit); c["edge"] = neglogp(rh[:, 0], rt[:, 0], cal, two_sided=True)
    if "C_z2" in Fn and "C_z2" in Fx:
        rh, rt = resid(Fn["C_z2"], Fx["C_z2"], pn, px, cal, False, fit, AMP_ORDER); c["C:z2"] = neglogp(rh[:, 0], rt[:, 0], cal, two_sided=True)
    if "U_z2" in Fx and U_NULL.exists():
        u = np.load(U_NULL)["U_z2"]; cl = np.flatnonzero(Fn["clean"]) if "clean" in Fn else np.arange(len(u)); cu = np.intersect1d(cal, cl) if cal is not None else cl
        assert len(u) == len(cl) and (cl == np.arange(len(cl))).all(), "u_null.npz must hold the clean null maps, which come first in the null tables"
        rh, rt = resid(u[:, None], Fx["U_z2"][:, None], pn[:len(u)], px, cu, False, None, U_ORDER); nh, nt = neglogp(rh[:, 0], rt[:, 0], cu, two_sided=True)
        full = np.zeros(len(Fn["B_z2"])); full[:len(u)] = nh; c["U:z2"] = (full, nt)
    if "D_z2" in Fn and "D_z2" in Fx:
        rh, rt = resid(Fn["D_z2"], Fx["D_z2"], pn, px, cal, False, fit, AMP_ORDER); c["D:z2"] = neglogp(rh[:, 0], rt[:, 0], cal, two_sided=True)
    for key, name in (("C_ps", "C:PS"), ("C_pdf", "C:pdf")):
        if key in Fn and key in Fx:
            c[name] = neglogp(*mahal(Fn[key], Fx[key], cal, fit), cal)
    if "SI" in Fn and "SI" in Fx and SI_NULL.exists():
        c["SI"] = si_column(Fn, Fx, cal)
    return c


def si_column(Fn, Fx, cal):
    """Split-information statistic: SI (low-pass minus high-pass regressor, 4 parameters), quadratic fit in the seed-0 DenseNet
    prediction, standardised residuals, Ledoit-Wolf Mahalanobis, upper tail. Its calibration set is the clean calibration maps plus
    the 4,444 fold-0 extension maps of null/si_null.npz -- the maps that neither the split regressors nor seed 0 trained on (the
    random training-realisation maps of the enlarged null are in-sample for them and only receive evaluated values)."""
    X = np.load(SI_NULL); N = len(Fn["SI"]); rest = np.setdiff1d(np.arange(N), cal); nx = len(Fx["SI"])
    dA, pA = np.vstack([Fn["SI"][cal], X["SI"]]), np.vstack([Fn["pred0"][cal], X["pred0"]]).astype(float); calA = np.arange(len(dA))
    dS, pS = np.vstack([Fx["SI"], Fn["SI"][rest]]), np.vstack([Fx["pred0"], Fn["pred0"][rest]]).astype(float)
    rh, rt = resid(dA, dS, pA, pS, calA, True); h, t = mahal(rh, rt, calA); nh, nt = neglogp(h, t, calA)
    out = np.empty(N); out[cal] = nh[:len(cal)]; out[rest] = nt[nx:]
    return out, nt[:nx]


COMBINE = os.environ.get("WL_COMBINE", "fisher")   # "fisher" (default) or "fisher_max:<lam>" = sum(-log p) + lam * max(-log p)


def combine(X):
    """X (N, n_stats) of -log p -> the per-map score. Fisher (sum) by default; fisher_max:<lam> adds lam times the largest -log p
    (10 Oct: synthetic benchmark +0.0085 / +0.0117 / +0.0124 at lam 1 / 2 / 3; public-test proxy +0.004 / +0.003 / 0.000)."""
    if COMBINE == "fisher":
        return X.sum(1)
    kind, lam = COMBINE.split(":"); assert kind == "fisher_max"; return X.sum(1) + float(lam) * X.max(1)


def score(Fn, Fx, cal=None, stats=None):
    c = columns(Fn, Fx, cal); stats = STATS if stats is None else stats; missing = [k for k in stats if k not in c]
    if missing:
        raise KeyError(f"statistics {missing} of WL_STATS={os.environ.get('WL_STATS', 'final_c')} are not available (features / null tables lack them)")
    return combine(np.column_stack([c[k][0] for k in stats])), combine(np.column_stack([c[k][1] for k in stats])), c


def load(f):
    d = np.load(f); return {k: d[k] for k in d.files}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--null", default=str(ROOT / "null" / "features.npz")); ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    Fn, Fx = load(a.null), load(a.features); sn, sx, c = score(Fn, Fx)
    assert np.isfinite(sx).all()
    json.dump({"ood_scores": [float(v) for v in sx]}, open(a.out, "w"))
    thr = np.quantile(sn, [0.99, 0.95]); print(f"wrote {a.out}: {len(sx)} scores; fraction above the null's 99th / 95th percentile: {(sx > thr[0]).mean():.3f} / {(sx > thr[1]).mean():.3f}")


if __name__ == "__main__":
    main()
