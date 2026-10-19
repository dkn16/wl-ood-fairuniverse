"""Benchmark and public-test proxy of the 14-statistic composition (final_c3 + the clean unconditional flow's ||z||^2/n at order 4 +
the nuisance flow's latent PDF; the 0.7615 leaderboard file's) for light variants, each with its own u_null.npz; reference rows:
the full final_c3 (12) and the 12-statistic G_477, when their tables exist.
    python light_eval_u.py <variant> [<variant> ...]"""
import os, sys
os.environ["WL_U_ORDER"] = "4"
names, sys.argv = sys.argv[1:], sys.argv[:1]
import light_eval as LE
S = LE.S; KEYS = list(S.FINAL_C) + ["U:z2", "B:pdf"]
G = [LE.LIGHT / "G_477" / "null_features.npz", LE.LIGHT / "G_477" / "bench" / "features.npz", LE.LIGHT / "G_477" / "test" / "features.npz"]
g = LE.evaluate(*[LE.load(f) for f in G], list(S.FINAL_C)) if all(f.exists() for f in G) else None
if g is not None: print(f"  {'G_477 (12 statistics)':>34s}: benchmark {g[0]:.4f}   proxy {g[1].mean():.4f}", flush=True)
for v in names:
    S.U_NULL = LE.LIGHT / v / "u_null.npz"
    b, p = LE.evaluate(LE.load(LE.LIGHT / v / "null_features.npz"), LE.load(LE.LIGHT / v / "bench" / "features.npz"), LE.load(LE.LIGHT / v / "test" / "features.npz"), KEYS)
    if g is None: print(f"  {v:>34s}: benchmark {b:.4f}   proxy {p.mean():.4f} ± {p.std():.4f} (10 splits)   [{len(KEYS)} statistics]", flush=True); continue
    d = p - g[1]; print(f"  {v:>34s}: benchmark {b:.4f}   proxy {p.mean():.4f} ({d.mean():+.4f} ± {d.std():.4f} vs G_477)   [{len(KEYS)} statistics]", flush=True)
