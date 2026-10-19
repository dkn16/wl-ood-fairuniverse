"""Paired proxy difference of two light variants over the same 10 calibration splits (light_eval.evaluate)."""
import sys, numpy as np
sys.argv, pair = sys.argv[:1], sys.argv[1:3]
import light_eval as LE
r = {v: LE.evaluate(LE.load(LE.LIGHT / v / "null_features.npz"), LE.load(LE.LIGHT / v / "bench" / "features.npz"), LE.load(LE.LIGHT / v / "test" / "features.npz"), list(LE.S.FINAL_C)) for v in pair}
d = r[pair[1]][1] - r[pair[0]][1]; print(f"{pair[1]} - {pair[0]}: proxy {d.mean():+.4f} ± {d.std():.4f} (per split: {np.round(d, 4).tolist()}), benchmark {r[pair[1]][0] - r[pair[0]][0]:+.4f}")
