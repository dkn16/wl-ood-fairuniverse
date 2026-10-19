"""Benchmark and public-test proxy of light variants against the full final_c3 (package scorer, order-3 amplitude fits).
    python light_eval.py <variant> [<variant> ...]      (one-flow variants, names starting with L1, are scored without A:z2)"""
import sys, numpy as np
from pathlib import Path
import os
REPO = Path(__file__).resolve().parents[1]
P = Path(os.environ.get("WL_PKG", str(REPO / "wlpkg")))                     # package directory (pipeline/, null/features.npz, work/bench, work/public_test)
sys.path.insert(0, str(P / "pipeline")); sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("FM_DATA_DIR", str(P / "data"))
import score as S, proxy as FS
LIGHT = Path(os.environ.get("WL_LIGHT", str(REPO / "work" / "light"))); meta = np.load(P / "work/bench/meta.npz"); fam, fams = meta["family"], meta["families"]


def evaluate(Fn, Fb, Ft, keys):
    clean = np.flatnonzero(Fn["clean"]); cb = S.columns(Fn, Fb); sn, sb = sum(cb[k][0] for k in keys)[clean], sum(cb[k][1] for k in keys)
    thr = np.quantile(sn, 1 - FS.GRID); bench = np.mean([np.mean([(sb[fam == g] > t).mean() for t in thr]) for g in fams]); pr = []
    for seed in range(10):
        perm = np.random.default_rng(seed).permutation(clean); cal, val = perm[:1010], perm[1010:]; c = S.columns(Fn, Ft, cal); pr.append(FS.proxy(sum(c[k][0] for k in keys), sum(c[k][1] for k in keys), val)[0])
    return bench, np.array(pr)


load = lambda f: {k: v for k, v in np.load(f).items()}
REF = [P / "null/features.npz", P / "work/bench/features.npz", P / "work/public_test/features.npz"]   # the full-step method's tables (optional reference)
full = evaluate(*[load(f) for f in REF], list(S.FINAL_C)) if all(f.exists() for f in REF) else None
if full is not None: print(f"  {'full final_c3 (3 flows)':>30s}: benchmark {full[0]:.4f}   proxy {full[1].mean():.4f}", flush=True)
for v in sys.argv[1:]:
    keys = [k for k in S.FINAL_C if not (v.startswith("L1") and k == "A:z2")]
    b, p = evaluate(load(LIGHT / v / "null_features.npz"), load(LIGHT / v / "bench" / "features.npz"), load(LIGHT / v / "test" / "features.npz"), keys)
    if full is None: print(f"  {v:>30s}: benchmark {b:.4f}   proxy {p.mean():.4f} ± {p.std():.4f} (10 splits)   [{len(keys)} statistics]", flush=True); continue
    d = p - full[1]; print(f"  {v:>30s}: benchmark {b:.4f} ({b - full[0]:+.4f})   proxy {p.mean():.4f} ({d.mean():+.4f} ± {d.std():.4f})   [{len(keys)} statistics]", flush=True)
