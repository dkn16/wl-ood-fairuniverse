#!/usr/bin/env python
"""
Null tables of the package: the 2,020 held-out simulated maps (20 realisations x 101 cosmologies, never used to train the
flows or the DenseNet seed 0; the realisation split of the research pipeline, seed 42) written as flat maps, then processed by
predict.py --null_mode (shape noise with the research pipeline's seeds, nuisance flow conditioned on DenseNet seed 0).

    python build_null.py --extract                 # writes null/heldout_maps.npy (2020, 132019) float16, noiseless
    python predict.py --maps null/heldout_maps.npy --null_mode --work null/work --out /dev/null
    cp null/work/features.npz null/features.npz
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
PUBLIC = os.environ.get("WL_DATA", "/pscratch/sd/d/dkn16/fair_universe_wl/public_data")      # the challenge's public training data (not part of the package)


def extract():
    os.environ["FM_DATA_DIR"] = PUBLIC; sys.path.insert(0, str(ROOT / "pipeline")); import fm_common as C
    mask = C.load_mask().astype(bool); cfg = json.loads((ROOT / "models" / "fm_cond4_xpred_v1" / "config.json").read_text())
    hold = np.array(cfg["holdout_realizations"]); ids = np.array([(c, r) for c in range(C.NCOSMO) for r in hold])
    flat = np.load(os.path.join(C.DATA_DIR, C.KAPPA_FILE), mmap_mode="r")          # (101, 256, n_observed) noiseless
    out = np.stack([flat[c, r] for c, r in ids]).astype(np.float16)
    labels = C.load_labels()[ids[:, 0], ids[:, 1]]
    (ROOT / "null").mkdir(exist_ok=True); np.save(ROOT / "null" / "heldout_maps.npy", out); np.savez(ROOT / "null" / "heldout_ids.npz", ids=ids, labels=labels, holdout_realizations=hold)
    print(f"null/heldout_maps.npy {out.shape} {out.dtype}; realisations {hold.tolist()}")


def extract_extra():
    """The other 44 realisations of DenseNet fold 0 (seed 0 never trained on them; the flows did): null/extra_maps.npy.
    Noise seeds continue after the 2,020 null maps (predict.py --noise_seed_base 2002020)."""
    os.environ["FM_DATA_DIR"] = PUBLIC; sys.path.insert(0, str(ROOT / "pipeline")); import fm_common as C
    f0 = np.sort(np.array_split(np.random.default_rng(42).permutation(C.NREAL), 4)[0]); _, hold = C.flow_split(20); assert np.isin(hold, f0).all()
    extra = np.array([r for r in f0 if r not in hold]); ids = np.array([(c, r) for c in range(C.NCOSMO) for r in extra])
    flat = np.load(os.path.join(C.DATA_DIR, C.KAPPA_FILE), mmap_mode="r"); out = np.stack([flat[c, r] for c, r in ids]).astype(np.float16)
    np.save(ROOT / "null" / "extra_maps.npy", out); np.savez(ROOT / "null" / "extra_ids.npz", ids=ids, labels=C.load_labels()[ids[:, 0], ids[:, 1]], realizations=extra)
    print(f"null/extra_maps.npy {out.shape}; {len(extra)} realisations of fold 0 not in the null: {extra.tolist()}")


def extract_random(n=4444, seed=2026):
    """Random (cosmology, realisation) pairs over ALL 256 realisations (the 2,020 null pairs excluded): every nuisance setting with
    ~n/256 cosmologies. Per map the DenseNet seed that never trained on its realisation (fold = seed) -> clean_seed_{a,b}.npy.
    Two halves null/extra_maps_{a,b}.npy for two interactive jobs."""
    os.environ["FM_DATA_DIR"] = PUBLIC; sys.path.insert(0, str(ROOT / "pipeline")); import fm_common as C
    folds = [np.sort(f) for f in np.array_split(np.random.default_rng(42).permutation(C.NREAL), 4)]; fold_of = np.zeros(C.NREAL, int)
    for k, f in enumerate(folds): fold_of[f] = k
    _, hold = C.flow_split(20); allpairs = np.array([(c, r) for c in range(C.NCOSMO) for r in range(C.NREAL) if r not in hold])
    ids = allpairs[np.sort(np.random.default_rng(seed).choice(len(allpairs), n, replace=False))]
    flat = np.load(os.path.join(C.DATA_DIR, C.KAPPA_FILE), mmap_mode="r"); lab = C.load_labels(); h = n // 2
    for part, sl in (("a", slice(0, h)), ("b", slice(h, n))):
        sel = ids[sl]; np.save(ROOT / "null" / f"extra_maps_{part}.npy", np.stack([flat[c, r] for c, r in sel]).astype(np.float16))
        np.save(ROOT / "null" / f"clean_seed_{part}.npy", fold_of[sel[:, 1]]); np.savez(ROOT / "null" / f"extra_ids_{part}.npz", ids=sel, labels=lab[sel[:, 0], sel[:, 1]], clean_seed=fold_of[sel[:, 1]])
    print(f"{n} random pairs: {len(np.unique(ids[:, 1]))} realisations, {len(np.unique(ids[:, 0]))} cosmologies; clean-seed counts {np.bincount(fold_of[ids[:, 1]], minlength=4).tolist()}")


def merge():
    """null/features.npz = the 2,020 held-out maps + the extra fold-0 realisations (in-sample for the flows, see README)."""
    a = np.load(ROOT / "null" / "work" / "features.npz"); parts = [p for p in (ROOT / "null" / "work_extra", ROOT / "null" / "work_extra_a", ROOT / "null" / "work_extra_b") if (p / "features.npz").exists()]
    assert parts, "no extra features yet"; bs = [np.load(p / "features.npz") for p in parts]
    keys = [k for k in a.files if all(k in b.files for b in bs)]; clean = np.concatenate([np.ones(len(a["B_z2"]), bool)] + [np.zeros(len(b["B_z2"]), bool) for b in bs])
    np.savez(ROOT / "null" / "features_2020.npz", **{k: a[k] for k in a.files}); np.savez(ROOT / "null" / "features.npz", clean=clean, **{k: np.concatenate([a[k]] + [b[k] for b in bs]) for k in keys})
    print(f"null/features.npz: {len(a['B_z2'])} + {' + '.join(str(len(b['B_z2'])) for b in bs)} maps from {[p.name for p in parts]} (the 2,020-map version kept as null/features_2020.npz)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--extract", action="store_true"); ap.add_argument("--extract_extra", action="store_true"); ap.add_argument("--extract_random", action="store_true"); ap.add_argument("--merge", action="store_true"); a = ap.parse_args()
    if a.extract: extract()
    if a.extract_extra: extract_extra()
    if a.extract_random: extract_random()
    if a.merge: merge()
