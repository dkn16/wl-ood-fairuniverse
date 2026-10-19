"""Solver comparison against the full-step reference latents (first 200 null maps): relative RMS latent error, correlation of the
per-map pixel-weighted ||z||^2/n with the reference, and its scatter relative to the reference's."""
import os, sys, glob, numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.environ.get("WL_PKG", os.path.join(REPO, "wlpkg")) + "/"; O = os.environ.get("WL_SOLVER_OUT", os.path.join(REPO, "work", "solver_cmp")) + "/"
only = sys.argv[1:]   # optional method prefixes
mask = np.load(P + "data/WIDE12H_bin2_2arcmin_mask.npy").astype(bool)
for flow, ref in (("C", "null/work/latent_C.npz"), ("A", "null/work/latent_A.npz"), ("B", "null/work/latent_B.npz")):
    R = np.load(P + ref); grid = R["grid"]; mb = np.stack([mask[r:r + 88, c:c + 88] for r, c in grid]); n = mb.sum((1, 2)).astype(float)
    zr = R["z"][:200].astype(np.float32); w = lambda z2: (z2 * n).sum(1) / n.sum(); z2r = w(R["z2"][:200].astype(float))
    print(f"flow {flow} (reference: {int(R['steps'])} {R['method']} steps): reference ||z||^2/n scatter over 200 maps {z2r.std():.5f}")
    runs = []
    for f in glob.glob(O + f"{flow}_*.npz"):
        d = np.load(f); m, st = str(d["method"]), int(d["steps"]); runs.append((st * (2 if m == "midpoint" else 1), m, st, d))
    for nfe, m, st, d in sorted(runs, key=lambda r: (r[0], r[1])):
        if only and not any(m.startswith(o) for o in only): continue
        z = d["z"][:200].astype(np.float32); err = np.sqrt(((z - zr) ** 2 * mb[None]).sum() / ((zr ** 2) * mb[None]).sum()); z2 = w(d["z2"][:200].astype(float))
        print(f"  {m + str(st):>14s} ({nfe:2d} evaluations): relative latent RMS error {err:.4f}; ||z||^2/n corr with reference {np.corrcoef(z2, z2r)[0, 1]:.4f}, mean {z2.mean():.4f} (ref {z2r.mean():.4f}), scatter ratio {z2.std() / z2r.std():.3f}")
