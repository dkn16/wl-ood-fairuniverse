"""
Synthetic-shift benchmark (8 Oct, user's proposal): every one of the 2,020 clean null maps with one synthetic distortion (family
n mod 14 of disc_distortions.FAMILIES, random strength, seeds 3_500_000 + n: the set the discriminator was validated on), with shape
noise applied inside the distortion (noise families modify it), written as flat test-like maps -> work/bench/maps.npy, plus
family / strength per map. Then: python predict.py --maps work/bench/maps.npy --work work/bench --out work/bench/result.json
"""
import os, sys, numpy as np
from pathlib import Path
from multiprocessing import Pool
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT.parent / "training" / "benchmark")); sys.path.insert(0, str(ROOT / "pipeline"))
os.environ["FM_DATA_DIR"] = "/pscratch/sd/d/dkn16/fair_universe_wl/public_data"
import fm_common as C, disc_distortions as D
MASK = C.load_mask().astype(bool); FLAT = np.load(ROOT / "null" / "heldout_maps.npy", mmap_mode="r"); IDS = np.load(ROOT / "null" / "heldout_ids.npz")["ids"]; STRENGTH = np.random.default_rng(321).random(len(IDS))


def one(n):
    m = np.zeros(C.SHAPE, np.float32); m[MASK] = FLAT[n]; fam = D.FAMILIES[n % len(D.FAMILIES)]; rng = np.random.default_rng(3_500_000 + n); other = None
    if fam == "mix":
        j = rng.integers(len(IDS)); other = np.zeros(C.SHAPE, np.float32); other[MASK] = FLAT[j]
    m, spec = D.distort(m, MASK, rng, fam, float(STRENGTH[n]), other); m = D.add_noise(m, MASK, rng, spec); return m[MASK].astype(np.float16)


if __name__ == "__main__":
    out = ROOT / "work" / "bench"; out.mkdir(parents=True, exist_ok=True)
    with Pool(32) as p: maps = np.stack(p.map(one, range(len(IDS)), chunksize=8))
    np.save(out / "maps.npy", maps); np.savez(out / "meta.npz", family=np.array([D.FAMILIES[n % len(D.FAMILIES)] for n in range(len(IDS))]), strength=STRENGTH, ids=IDS, families=np.array(D.FAMILIES))
    print(f"{out / 'maps.npy'} {maps.shape}; {len(D.FAMILIES)} families x {len(IDS) // len(D.FAMILIES)} maps")
