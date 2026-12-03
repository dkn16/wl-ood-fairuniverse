"""
Null / benchmark / public-test tables for the final composition (9 Oct): the clean-signal flow's latents (latent_C.npz) and the
split-information regressors (split.npz) for every package work directory, the SI calibration table null/si_null.npz, the
extended features and the merged null.
  --copy_clean       copy the research clean-flow latents (bit-identical to the package's own flow-C step: spot check on 8 test maps,
                     max |diff| 0; same maps, noise seeds and conditioning files) into null/work, work/bench, work/public_test;
                     the 4,444 random extra null maps get theirs from wl_flowmatching/run_nodeA.sh (package inputs)
  --split SETS --gpu k   run regressors.split_run on the comma-separated sets (null, extra_a, extra_b, fold0ext, bench, test)
  --assemble         si_null.npz, features.extend for every work dir, build_null.merge
  --si_null          si_null.npz alone (from null/work_fold0ext/split.npz and $SEED0_FOLD0EXT)
"""
import argparse, os, shutil, sys, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT / "pipeline"))
RC = "/pscratch/sd/d/dkn16/fair_universe_wl/fm_runs/fm_cond4_xpred_clean_v1/"; TEST = "/pscratch/sd/d/dkn16/fair_universe_wl/public_data/WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy"
SETS = {"null": ("null/heldout_maps.npy", 2_000_000, "null/work"), "extra_a": ("null/extra_maps_a.npy", 2_002_020, "null/work_extra_a"),
        "extra_b": ("null/extra_maps_b.npy", 2_004_242, "null/work_extra_b"), "fold0ext": ("null/extra_maps.npy", 2_002_020, "null/work_fold0ext"),
        "bench": ("work/bench/maps.npy", None, "work/bench"), "test": (TEST, None, "work/public_test")}
SEED0_FOLD0EXT = os.environ.get("SEED0_FOLD0EXT", "/pscratch/sd/d/dkn16/fair_universe_wl/bnn_runs/variants_261009/custom/seed0/infer_fold0ext.npz")   # seed-0 DenseNet, view-averaged (pred0 convention)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--copy_clean", action="store_true"); ap.add_argument("--split", default=None); ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--assemble", action="store_true"); ap.add_argument("--si_null", action="store_true"); a = ap.parse_args()
    if a.copy_clean:
        for src, dst in (("latent_holdout_dn0_b20_obs.npz", "null/work"), ("latent_bench_b20_obs.npz", "work/bench"), ("latent_test_dn4ens_b20_obs.npz", "work/public_test")):
            shutil.copyfile(RC + src, ROOT / dst / "latent_C.npz"); print(f"copied {src} -> {dst}/latent_C.npz", flush=True)
    if a.split:
        import regressors as RG
        for key in a.split.split(","):
            maps, seed, work = SETS[key]; w = ROOT / work; w.mkdir(parents=True, exist_ok=True); flat = np.load(ROOT / maps if not maps.startswith("/") else maps, mmap_mode="r")
            flat = RG.noisy(flat, seed) if seed is not None else np.asarray(flat, np.float32); RG.split_run(flat, w, gpu=a.gpu); print(f"{key}: {w}/split.npz ({len(flat)} maps)", flush=True)
    if a.assemble or a.si_null:
        s = np.load(ROOT / "null/work_fold0ext/split.npz"); p0 = np.load(SEED0_FOLD0EXT)["fold0ext_mean"]; assert len(p0) == len(s["SI"])
        np.savez(ROOT / "null/si_null.npz", SI=s["SI"], pred0=p0, ids=np.load(ROOT / "null/extra_ids.npz")["ids"][: len(p0)]); print(f"null/si_null.npz: {len(p0)} fold-0 extension maps")
    if a.assemble:
        import features, build_null
        for work in ("null/work", "null/work_extra_a", "null/work_extra_b", "work/bench", "work/public_test"):
            d = features.extend(ROOT / work); print(f"{work}: features keys now include C_z2 {'C_z2' in d}, SI {'SI' in d}")
        build_null.merge()


if __name__ == "__main__":
    main()
