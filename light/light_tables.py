"""
Calibration tables of a light variant (16 Oct). For each package set (null, extra a/b, benchmark, public test) a separate work dir under
LIGHT/<variant>/ with symlinks to the set's regressor outputs and the variant's flow latents in the slots the package expects:
latent_C (clean-flow statistics), latent_B (the four nuisance-flow statistics, here also from the clean flow), latent_A (cosmology-only
flow; for one-flow variants a placeholder, its A_z2 is not scored). Then features.compute + extend, and the merged null table.
    python light_tables.py <variant> <clean-flow tag> [<cosmology-flow tag> [<nuisance-flow tag> [<unconditional clean-flow tag>]]]     e.g.  L1_euler20 C20e      L2_euler10 C10e A10e
"""
import os, sys, numpy as np
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
P = Path(os.environ.get("WL_PKG", str(REPO / "wlpkg")))                     # package directory: pipeline/ with models/, data/, null/, work/
sys.path.insert(0, str(P / "pipeline")); sys.path.insert(0, str(P / "vendor"))
LIGHT = Path(os.environ.get("WL_LIGHT", str(REPO / "work" / "light")))      # output: one directory per variant
TEST = os.environ.get("WL_TEST", os.path.join(os.environ.get("WL_DATA", str(REPO / "data")), "WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy"))
os.environ.setdefault("FM_DATA_DIR", str(P / "data")); os.environ.setdefault("FM_RUNS_DIR", str(P / "models")); os.environ.setdefault("FM_BLOCKS", "20")
SETS = {"null": ("null/heldout_maps.npy", 2_000_000, "null/work"), "extra_a": ("null/extra_maps_a.npy", 2_002_020, "null/work_extra_a"),
        "extra_b": ("null/extra_maps_b.npy", 2_004_242, "null/work_extra_b"), "bench": ("work/bench/maps.npy", None, "work/bench"), "test": (TEST, None, "work/public_test")}
LINKS = ("conditioning.npz", "split.npz", "cond_dn4ens.npy", "cond_dn0.npy", "cond_bnn.npy", "densenet.npz", "bnn.npz")


def main():
    variant, ctag = sys.argv[1], sys.argv[2]; atag = sys.argv[3] if len(sys.argv) > 3 else None; btag = sys.argv[4] if len(sys.argv) > 4 else ctag
    utag = sys.argv[5] if len(sys.argv) > 5 else None      # unconditional clean flow (U:z2; latents only for null, bench, test)
    import features
    out = {}; only = os.environ.get("LIGHT_SETS", ",".join(SETS)).split(",")     # LIGHT_SETS: a subset of the sets (the null merge needs null, extra_a, extra_b)
    for key, (maps, seed, work) in SETS.items():
        if key not in only: continue
        src = P / work; d = LIGHT / variant / key; d.mkdir(parents=True, exist_ok=True)
        for f in LINKS:
            if (src / f).exists() and not (d / f).exists(): os.symlink(src / f, d / f)
        for slot, tag in (("latent_C.npz", ctag), ("latent_B.npz", btag), ("latent_A.npz", atag or ctag)):
            if (d / slot).exists() or (d / slot).is_symlink(): (d / slot).unlink()
            os.symlink(src / f"latent_{tag}.npz", d / slot)
        if (d / "latent_U.npz").exists() or (d / "latent_U.npz").is_symlink(): (d / "latent_U.npz").unlink()
        if utag and (src / f"latent_{utag}.npz").exists(): os.symlink(src / f"latent_{utag}.npz", d / "latent_U.npz")
        if (d / "features.npz").exists(): (d / "features.npz").unlink()
        flat = np.load(maps if maps.startswith("/") else P / maps, mmap_mode="r")
        features.compute(flat, d, seed, log=lambda *a: None); features.extend(d, log=lambda *a: None); out[key] = d / "features.npz"
        print(f"{variant}/{key}: features for {len(flat)} maps", flush=True)
    if not all(k in out for k in ("null", "extra_a", "extra_b")): return
    a, bs = np.load(out["null"]), [np.load(out["extra_a"]), np.load(out["extra_b"])]
    keys = [k for k in a.files if all(k in b.files for b in bs)]; clean = np.concatenate([np.ones(len(a["B_z2"]), bool)] + [np.zeros(len(b["B_z2"]), bool) for b in bs])
    if "U_z2" in a.files: np.savez(LIGHT / variant / "u_null.npz", U_z2=a["U_z2"]); print(f"{variant}: u_null.npz ({len(a['U_z2'])} clean null maps)")
    np.savez(LIGHT / variant / "null_features.npz", clean=clean, **{k: np.concatenate([a[k]] + [b[k] for b in bs]) for k in keys}); print(f"{variant}: merged null {len(clean)} maps")


if __name__ == "__main__":
    main()
