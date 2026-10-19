"""
Per-map features of the pipeline, computed from the two flows' latent files and the raw maps. One function for null maps and
for the maps to be scored, so both go through the same code; the output is a single .npz per set.

  B_ps    (N, 11)  latent power spectrum of the nuisance flow / masked-white reference, 62 rings averaged over the 20 blocks,
                   then 11 log-spaced bands                                           (analyze_latent_ps.map_features, band_average)
  B_z2    (N,)     ||z||^2 / n of the nuisance flow, pixel-weighted over the 20 blocks
  A_z2    (N,)     the same for the cosmology-only flow
  B_pdf   (N, 40)  sqrt(histogram counts + 3/8) of the nuisance-flow latent values, 40 bins   (latent_pdf.compute)
  B_phase (N, 26)  phase statistics of the nuisance-flow latent                               (latent_phase.features)
  B_scat  (N, 21)  orientation-averaged normalised second-order scattering coefficients on stitched 176-px fields (J = 7, L = 8)
  LS      (N, 2)   log power of the raw map in the two largest-scale bands (>= 176 px, 88-176 px), masked-white normalised
  B_edge  (N,)     mask-edge statistic: mean of z within 6 px of a masked / block-border pixel minus the interior mean
  B_coupling (N,)  large-scale / small-scale coupling: per map, the slope across the 20 blocks of the block's ||z||^2/n (nuisance flow)
                   on the large-scale convergence at the block (noisy map Gaussian-smoothed over 88 px, mask-normalised, / MAP_STD,
                   averaged over the block's observed pixels); the position-dependent power that the block flow cannot see
  C_z2    (N,)     ||z||^2 / n of the clean-signal flow (observation as its interpolant at t = 0.522), pixel-weighted  [extend()]
  SI      (N, 4)   split-information difference: low-pass minus high-pass regressor (split.npz)                            [extend()]
  C_ps, C_pdf      latent PS (11 bands) and one-point PDF (40 bins) of the clean-signal flow                              [extend()]
  + the regressor arrays of conditioning.npz (cond_dn4ens, cond_dn0, cond_bnn, cov0, pred0, bnn_epi)

    python features.py --maps <flat .npy> --work <dir with latent_B.npz, latent_A.npz, conditioning.npz> [--noise_seed_base N]
"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
os.environ.setdefault("FM_DATA_DIR", str(ROOT / "data")); os.environ.setdefault("FM_RUNS_DIR", str(ROOT / "models"))
sys.path.insert(0, str(HERE))
import fm_common as C
from analyze_latent_ps import map_features, band_average
import latent_pdf, latent_phase, latent_scattering, largescale_ps

NBAND, FIELD, J = 12, 176, 7


def npix(grid, mask):
    return np.array([mask[r:r + C.BLOCK_H, c:c + C.BLOCK_W].sum() for r, c in grid], float)


def z2_weighted(latent_file, mask):
    d = np.load(latent_file); n = npix(d["grid"], mask); return (d["z2"].astype(np.float64) * n).sum(1) / n.sum()


def scattering(latent_file, log=print):
    import torch
    from kymatio.scattering2d.frontend.torch_frontend import ScatteringTorch2D as Scattering2D
    S = Scattering2D(J=J, shape=(FIELD, FIELD), L=latent_scattering.L, max_order=2).cuda()
    R1, R2, pairs, nd = latent_scattering.reducer(latent_scattering.meta_from_psi(S), J)
    s1, s2 = latent_scattering.compute(latent_file, S, R1, R2, FIELD, 16); pairs = np.array(pairs)
    return np.log((s2.reshape(len(s2), len(pairs), nd) / s1[:, pairs[:, 0]][:, :, None]).mean(-1))


_G = {}
def _kappa_large_one(args):
    n, noise_seed_base = args; flat, mask, wm, grid, sigma = _G["flat"], _G["mask"], _G["wm"], _G["grid"], _G["sigma"]; m = np.zeros(C.SHAPE, np.float32); m[mask] = flat[n]
    if noise_seed_base is not None:
        m = m + C.NOISE_SIGMA * np.random.default_rng(noise_seed_base + n).standard_normal(C.SHAPE, dtype=np.float32) * mask
    from scipy import ndimage
    sm = ndimage.gaussian_filter(m, sigma) / np.maximum(wm, 1e-3) / C.MAP_STD
    return np.array([sm[r:r + C.BLOCK_H, c:c + C.BLOCK_W][mask[r:r + C.BLOCK_H, c:c + C.BLOCK_W]].mean() for r, c in grid])


def coupling(flat, latent_file, mask, noise_seed_base=None, sigma=88, workers=None):
    """Slope of the block ||z||^2/n on the large-scale kappa at the block, per map (parallel over maps)."""
    from scipy import ndimage; from multiprocessing import Pool
    d = np.load(latent_file); grid = d["grid"]; z2 = d["z2"].astype(np.float64); N = len(z2)
    _G.update(flat=flat, mask=mask, wm=ndimage.gaussian_filter(mask.astype(np.float32), sigma), grid=grid, sigma=sigma)
    workers = workers or int(os.environ.get("WL_WORKERS", "16"))
    with Pool(workers) as pool:
        kL = np.array(pool.map(_kappa_large_one, [(n, noise_seed_base) for n in range(N)], chunksize=16))
    kc = kL - kL.mean(1, keepdims=True); yc = z2 - z2.mean(1, keepdims=True); return (kc * yc).sum(1) / (kc ** 2).sum(1)


def _edge_one(n):
    z = _G["z"][n].astype(np.float32); return float(z[_G["edge"]].mean() - z[_G["inner"]].mean())


def edge_mean(latent_file, mask, workers=None, chunk=2000):
    """Mask-edge statistic: mean of the nuisance-flow latent within 6 px of a masked or block-border pixel minus the interior mean
    (per map over the 20 blocks). Targets additive patterns correlated with the mask (synthetic benchmark: the ten see 21 % of them,
    this statistic 60 %); zero on InD (scatter 0.006)."""
    from scipy import ndimage; from multiprocessing import Pool
    d = np.load(latent_file); grid = d["grid"]; mb = np.stack([mask[r:r + C.BLOCK_H, c:c + C.BLOCK_W] for r, c in grid])
    workers = workers or int(os.environ.get("WL_WORKERS", "16"))
    edge = np.stack([m & ~ndimage.binary_erosion(m, iterations=6, border_value=0) for m in mb]); _G.update(edge=edge, inner=mb & ~edge); z = d["z"]; out = []
    for s in range(0, len(z), chunk):
        _G["z"] = z[s:s + chunk]
        with Pool(workers) as pool: out.append(np.array(pool.map(_edge_one, range(len(_G["z"])), chunksize=8)))
    return np.concatenate(out)


def compute(flat, work, noise_seed_base=None, log=print):
    work = Path(work); mask = C.load_mask().astype(bool); t0 = time.time(); fB, fA = work / "latent_B.npz", work / "latent_A.npz"
    assert fB.exists() and fA.exists() and (work / "conditioning.npz").exists(), f"{work}: latent_B.npz, latent_A.npz and conditioning.npz are needed"
    out = {}
    ratio_k, _, _, dB = map_features(str(fB)); out["B_ps"] = band_average(ratio_k, NBAND); assert dB["z"].shape[1] == 20 and out["B_ps"].shape[1] == 11
    out["B_z2"], out["A_z2"] = z2_weighted(fB, mask), z2_weighted(fA, mask); log(f"  latent PS and amplitudes done ({time.time() - t0:.0f}s)")
    raw, _ = latent_pdf.compute(str(fB)); out["B_pdf"] = np.sqrt(raw["raw"] + 0.375); log(f"  latent PDF done ({time.time() - t0:.0f}s)")
    uni, coh, pof = latent_phase.features(str(fB)); out["B_phase"] = np.column_stack([uni, coh, pof]); log(f"  phase done ({time.time() - t0:.0f}s)")
    out["B_scat"] = scattering(str(fB), log); log(f"  scattering done ({time.time() - t0:.0f}s)")
    M, _ = largescale_ps.band_matrix(C.SHAPE); norm = float(mask.sum())
    def get_map(n):
        m = np.zeros(C.SHAPE, np.float32); m[mask] = flat[n]; return m
    out["LS"] = np.log(largescale_ps.band_powers(get_map, len(flat), mask, M, norm, noise_seed_base)[:, :2]); log(f"  map power spectrum done ({time.time() - t0:.0f}s)")
    out["B_coupling"] = coupling(flat, fB, mask, noise_seed_base); log(f"  large-scale / small-scale coupling done ({time.time() - t0:.0f}s)")
    out["B_edge"] = edge_mean(fB, mask); log(f"  mask-edge statistic done ({time.time() - t0:.0f}s)")
    c = np.load(work / "conditioning.npz"); out.update({k: c[k] for k in c.files})
    N = len(flat); assert all(len(v) == N for v in out.values()), {k: v.shape for k, v in out.items()}
    np.savez(work / "features.npz", **out); log(f"saved {work / 'features.npz'}: " + ", ".join(f"{k} {v.shape}" for k, v in out.items()))
    return out


def extend(work, log=print):
    """Add C_z2 (latent_C.npz) and SI (split.npz) to an existing features.npz (the statistics added on 9 Oct); no-op if present."""
    work = Path(work); f = work / "features.npz"; d = dict(np.load(f)); N = len(d["B_z2"]); added = []
    if "C_z2" not in d and (work / "latent_C.npz").exists():
        z = np.load(work / "latent_C.npz"); assert len(z["z2"]) == N and np.array_equal(z["grid"], np.load(work / "latent_B.npz")["grid"])
        d["C_z2"] = z2_weighted(work / "latent_C.npz", C.load_mask().astype(bool)); added.append("C_z2")
    if "U_z2" not in d and (work / "latent_U.npz").exists():     # unconditional x-prediction flow, 17 blocks (10 Oct)
        z = np.load(work / "latent_U.npz"); assert len(z["z2"]) == N; d["U_z2"] = z2_weighted(work / "latent_U.npz", C.load_mask().astype(bool)); added.append("U_z2")
    if "D_z2" not in d and (work / "latent_D.npz").exists():     # clean cosmology-only flow (10 Oct)
        z = np.load(work / "latent_D.npz"); assert len(z["z2"]) == N and np.array_equal(z["grid"], np.load(work / "latent_B.npz")["grid"])
        d["D_z2"] = z2_weighted(work / "latent_D.npz", C.load_mask().astype(bool)); added.append("D_z2")
    if "C_ps" not in d and (work / "latent_C.npz").exists():     # clean-flow latent PS and one-point PDF (10 Oct)
        fc = work / "features_C.npz"
        if fc.exists():
            e = np.load(fc); d["C_ps"], d["C_pdf"] = e["C_ps"], e["C_pdf"]
        else:
            rk, _, _, _ = map_features(str(work / "latent_C.npz")); d["C_ps"] = band_average(rk, NBAND); raw, _ = latent_pdf.compute(str(work / "latent_C.npz")); d["C_pdf"] = np.sqrt(raw["raw"] + 0.375)
        assert len(d["C_ps"]) == N and len(d["C_pdf"]) == N; added += ["C_ps", "C_pdf"]
    if "SI" not in d and (work / "split.npz").exists():
        si = np.load(work / "split.npz")["SI"]; assert len(si) == N; d["SI"] = si; added.append("SI")
    if added:
        np.savez(f, **d); log(f"  features.npz extended with {added}")
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--maps", required=True); ap.add_argument("--work", required=True)
    ap.add_argument("--noise_seed_base", type=int, default=None); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    flat = np.load(a.maps, mmap_mode="r"); flat = flat[: a.limit] if a.limit else flat
    compute(flat, a.work, a.noise_seed_base)


if __name__ == "__main__":
    main()
