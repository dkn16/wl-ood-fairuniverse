"""Regressor outputs for the map sets of the light tables: the steps of wlpkg/predict.py before the flows (DenseNet / BNN ensembles
-> conditioning.npz, cond_dn0.npy, cond_dn4ens.npy, cond_bnn.npy, densenet.npz, bnn.npz; low- / high-pass DenseNets -> split.npz),
with the same shape-noise seeds, so that run_light_ab2.sh (flow latents) and light_tables.py (features, null tables) can follow.

    python prepare_sets.py [null extra_a extra_b bench test] [--gpu 0]           # writes into $WL_PKG/<work dir of the set>
    python prepare_sets.py null --limit 64 --out_root /tmp/check                  # first 64 maps into /tmp/check/null (a check)

Sets (maps, shape-noise seed base, work dir): null = null/heldout_maps.npy (2,000,000, null/work), extra_a / extra_b =
null/extra_maps_{a,b}.npy (2,002,020 / 2,004,242, null/work_extra_{a,b}; per-map clean DenseNet seed null/clean_seed_{a,b}.npy),
bench = work/bench/maps.npy (noise already in the maps, work/bench), test = $WL_TEST (public test maps, work/public_test).
Prerequisites: build_null.py --extract / --extract_extra (null maps), build_benchmark.py (benchmark maps), $WL_PKG/models.
"""
import argparse, os, shutil, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
P = Path(os.environ.get("WL_PKG", str(REPO / "wlpkg")))                     # package directory: pipeline/ with models/, data/, null/, work/
sys.path.insert(0, str(P / "pipeline"))
TEST = os.environ.get("WL_TEST", os.path.join(os.environ.get("WL_DATA", str(REPO / "data")), "WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy"))
os.environ.setdefault("FM_DATA_DIR", str(P / "data")); os.environ.setdefault("FM_RUNS_DIR", str(P / "models"))
SETS = {"null": ("null/heldout_maps.npy", 2_000_000, "null/work", None),
        "extra_a": ("null/extra_maps_a.npy", 2_002_020, "null/work_extra_a", "null/clean_seed_a.npy"),
        "extra_b": ("null/extra_maps_b.npy", 2_004_242, "null/work_extra_b", "null/clean_seed_b.npy"),
        "bench": ("work/bench/maps.npy", None, "work/bench", None),
        "test": (TEST, None, "work/public_test", None)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("sets", nargs="*", default=list(SETS)); ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--out_root", default=None); a = ap.parse_args()
    import regressors as R
    for key in a.sets:
        maps, seed, work, cs = SETS[key]
        work = (Path(a.out_root) / key) if a.out_root else (P / work); work.mkdir(parents=True, exist_ok=True)
        flat = np.load(maps if os.path.isabs(maps) else P / maps, mmap_mode="r")
        if a.limit: flat = flat[: a.limit]
        if cs:
            c = np.load(P / cs); np.save(work / "clean_seed.npy", c[: len(flat)])
        x = R.noisy(flat, seed) if seed is not None else flat
        if not (work / "conditioning.npz").exists(): R.run(x, work, gpu=a.gpu)
        if not (work / "split.npz").exists(): R.split_run(x, work, gpu=a.gpu)
        print(f"{key}: regressor outputs for {len(flat)} maps in {work}", flush=True)


if __name__ == "__main__":
    main()
