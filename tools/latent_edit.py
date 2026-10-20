"""Latent-space editing (explainability illustration, 19-20 Oct): one public test map flagged by the clean 4-parameter flow's
latent amplitude. The map is integrated to its latent (50 midpoint steps, as the full-step tables) and the latent is edited to be
InD-like, then the edited and the unedited latents are integrated back to map space with the same flow and conditioning.
  amp: the latent is rescaled so that its ||z||^2/n equals the null fit's expectation for the map's predicted parameters.
  pdf: in addition, the latent values are quantile-mapped onto the mean one-point PDF of the clean null maps (the 40 bins of the
       PDF statistic; within a bin the values follow N(0, 1)), keeping their order, before the amplitude rescaling.
  pdf_keepmean: as pdf, but the map's own latent mean is kept (the target PDF is shifted to it): only the width and shape of
       the PDF are edited.
The edited map is re-encoded and its amplitude, PDF and power-spectrum p-values are computed against the null tables.
    python latent_edit.py <map index> <out.npz> [amp | pdf]     (WL_PKG: package with the full-step tables; WL_TEST: test maps)"""
import os, sys
from pathlib import Path
import numpy as np, torch

REPO = Path(__file__).resolve().parents[1]; P = Path(os.environ.get("WL_PKG", str(REPO / "wlpkg")))
TEST = os.environ.get("WL_TEST", os.path.join(os.environ.get("WL_DATA", str(REPO / "data")), "WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy"))
os.environ.setdefault("FM_DATA_DIR", str(P / "data")); os.environ.setdefault("FM_RUNS_DIR", str(P / "models")); os.environ.setdefault("FM_BLOCKS", "20")
os.environ.setdefault("WL_STATS", "final_c"); os.environ.setdefault("WL_AMP_ORDER", "3")
sys.path.insert(0, str(P / "pipeline"))
import fm_common as C, score as S, latent_pdf
from compute_latent_ps import load_run
from analyze_latent_ps import band_average
from scipy import stats
T0, STEPS = 0.522, 50


def main():
    n, out = int(sys.argv[1]), sys.argv[2]; mode = sys.argv[3] if len(sys.argv) > 3 else "amp"; dev = torch.device("cuda")
    mask = C.load_mask().astype(bool); m = np.zeros(C.SHAPE, np.float32); m[mask] = np.asarray(np.load(TEST, mmap_mode="r")[n], np.float32)
    grid = C.fixed_block_grid(); G = len(grid)
    mb = torch.from_numpy(np.stack([mask[r:r + C.BLOCK_H, c:c + C.BLOCK_W] for r, c in grid]).astype(np.float32))[:, None].to(dev)
    x1 = torch.from_numpy(np.stack([(m / C.MAP_STD)[r:r + C.BLOCK_H, c:c + C.BLOCK_W] for r, c in grid]))[:, None].to(dev)
    run, cfg, model, use_cond, ckpt = load_run("fm_cond4_xpred_clean_v1", "ema_step60000.pt", dev, "ema")
    cond = np.load(P / "work" / "public_test" / "cond_dn4ens.npy")[n]
    y = torch.from_numpy(((cond - np.array(cfg["label_mean"])) / np.array(cfg["label_std"])).astype(np.float32))[None].repeat(G, 1).to(dev)
    amp = lambda z: float(((z.float() ** 2) * mb).sum() / mb.sum())
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        enc = lambda xb: C.integrate(model, T0 * xb * mb, mb, y, T0, 0.0, STEPS, "midpoint").float() * mb
        dec = lambda z: C.integrate(model, z * mb, mb, y, 0.0, T0, STEPS, "midpoint").float() * mb / T0
        z = enc(x1)
        # null expectation of the amplitude at this map's parameters (the package's cubic fit) and the null residual scatter
        Fn, Ft = S.load(P / "null" / "features.npz"), S.load(P / "work" / "public_test" / "features.npz"); cal, fit = S.roles(Fn)
        rh, rt = S.resid(Fn["C_z2"], Ft["C_z2"], Fn["cond_dn0"].astype(float), Ft["cond_dn4ens"].astype(float), cal, False, fit, S.AMP_ORDER)
        target = float(Ft["C_z2"][n] - rt[n, 0]); sig = float(rh[np.flatnonzero(Fn["clean"]), 0].std())
        a0 = amp(z); ze = z
        if mode in ("pdf", "pdf_keepmean"):  # quantile mapping onto the clean null maps' mean latent PDF
            ze = pdf_match(z, mb, Fn, keep_mean=mode == "pdf_keepmean")
        s = np.sqrt(target / amp(ze)); ze = ze * s
        xr, xe = dec(z), dec(ze); ze_re = enc(xe); a_e = amp(ze_re)
        g = torch.Generator(device=dev).manual_seed(0); white = 0                  # the masked white-noise reference of the PS statistic
        for _ in range(64): white = white + C.radial_power_spectrum(torch.randn((G, 1, C.BLOCK_H, C.BLOCK_W), device=dev, generator=g) * mb)[1]
        white = (white / 64).cpu().numpy()
    pv = lambda a: float(np.exp(-S.neglogp(rh[:, 0], np.array([a - target]), cal, two_sided=True)[1][0]))
    feats = {k: latent_feats(v, mb, white) for k, v in (("orig", z), ("edited latent", ze), ("edited map re-encoded", ze_re))}
    stored = {"C_ps": Ft["C_ps"][n], "C_pdf": Ft["C_pdf"][n]}
    for k in ("C_ps", "C_pdf"):
        print(f"  check: recomputed {k} of the original latent vs stored: max |diff| {np.abs(feats['orig'][k] - stored[k]).max():.2e}")
    pmd = lambda key, x: float(np.exp(-S.neglogp(*S.mahal(Fn[key], x[None], cal, fit), cal)[1][0]))
    ptab = {k: {"amplitude": pv(f["amp"]), "PDF": pmd("C_pdf", f["C_pdf"]), "PS": pmd("C_ps", f["C_ps"])} for k, f in feats.items()}
    for k, v in ptab.items(): print(f"  {k:>22s}: " + ", ".join(f"p({q}) = {x:.1e}" for q, x in v.items()))

    def assemble(xb):
        acc = np.zeros(C.SHAPE, np.float32); cnt = np.zeros(C.SHAPE, np.float32); xb = xb[:, 0].cpu().numpy()
        for (r, c), b in zip(grid, xb):
            acc[r:r + C.BLOCK_H, c:c + C.BLOCK_W] += b; cnt[r:r + C.BLOCK_H, c:c + C.BLOCK_W] += 1
        cov = (cnt > 0) & mask; return np.where(cov, acc / np.maximum(cnt, 1), 0.0) * C.MAP_STD, cov
    orig, cov = assemble(x1); rec, _ = assemble(xr); edit, _ = assemble(xe)
    rt_err = np.sqrt(((rec - orig)[cov] ** 2).mean() / (orig[cov] ** 2).mean())
    print(f"map {n}: params {np.round(cond, 3).tolist()}; amplitude {a0:.5f} (stored full-step {Ft['C_z2'][n]:.5f}), null expectation {target:.5f}, "
          f"null scatter {sig:.5f} -> {(a0 - target) / sig:+.1f} sigma, p {pv(a0):.1e}; latent scale {s:.5f}")
    print(f"round trip (unedited latent -> map): relative RMS error {rt_err:.2e}; edited map re-encoded: amplitude {a_e:.5f} "
          f"({(a_e - target) / sig:+.1f} sigma, p {pv(a_e):.2f}); |edit - orig| RMS / map RMS {np.sqrt(((edit - orig)[cov] ** 2).mean() / (orig[cov] ** 2).mean()):.3e}")
    np.savez(out, n=n, mode=mode, orig=orig, rec=rec, edit=edit, covered=cov, mask=mask, cond=cond, amp=a0, target=target, sigma=sig, scale=s,
             amp_edit=a_e, p=pv(a0), p_edit=pv(a_e), roundtrip=rt_err, p_pdf=ptab["orig"]["PDF"], p_pdf_edit=ptab["edited map re-encoded"]["PDF"],
             p_ps=ptab["orig"]["PS"], p_ps_edit=ptab["edited map re-encoded"]["PS"])


def latent_feats(z, mb, white):
    """The clean flow's latent statistics of one map from its block latents (G, 1, H, W): amplitude ||z||^2/n, the 40-bin PDF
    feature sqrt(counts + 3/8) and the 11-band PS feature (block PS over masked white noise), as in features.extend."""
    zz = z.float(); m = mb > 0.5; v = zz[m].cpu().numpy()
    counts = np.bincount(np.searchsorted(latent_pdf.edges(), v, side="left"), minlength=len(latent_pdf.edges()) + 1)
    ps = C.radial_power_spectrum(zz * mb)[1].cpu().numpy(); ratio = (ps[:, 1:] / np.maximum(white[:, 1:], 1e-12)).mean(0)[None]
    return {"amp": float((v ** 2).mean()), "C_pdf": np.sqrt(counts + 0.375), "C_ps": band_average(ratio, 12)[0]}


def pdf_match(z, mb, Fn, keep_mean=False):
    """Quantile-map the observed latent values onto the clean null maps' mean PDF (counts per bin of the PDF statistic), keeping
    their order; inside a bin the target values are distributed as N(0, 1) restricted to the bin."""
    m = mb > 0.5; v = z[m].float().cpu().numpy(); N = len(v)
    clean = np.flatnonzero(Fn["clean"]); ct = np.maximum((Fn["C_pdf"][clean].astype(float) ** 2 - 0.375).mean(0), 0); ct = ct / ct.sum()
    e = np.concatenate([[-np.inf], latent_pdf.edges(), [np.inf]]); Fe = np.concatenate([[0], np.cumsum(ct)])     # target CDF at the bin edges
    u = (np.argsort(np.argsort(v)) + 0.5) / N; j = np.clip(np.searchsorted(Fe, u, side="right") - 1, 0, len(ct) - 1)
    pa, pb = stats.norm.cdf(e[j]), stats.norm.cdf(e[j + 1]); f = (u - Fe[j]) / np.maximum(Fe[j + 1] - Fe[j], 1e-300)
    x = stats.norm.ppf(np.clip(pa + f * (pb - pa), 1e-300, 1 - 1e-16))
    if keep_mean: x = x - x.mean() + v.mean()                       # same ranks; the map's own latent mean restored
    out = z.clone().float(); out[m] = torch.from_numpy(x.astype(np.float32)).to(z.device); return out * mb


if __name__ == "__main__":
    main()
