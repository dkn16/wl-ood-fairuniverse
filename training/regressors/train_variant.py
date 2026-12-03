"""
DenseNet regressor variants for the split-information tests (9 Oct; user's idea: a regressor trained on CLEAN maps, applied to the
clean flow's denoised prediction, compared with the noisy-map DenseNet; and the low-/high-pass split-scale test). Same recipe and
realisation split as DenseNet seed 0 (val fold 0 of 4, split seed 42: the 2,020 null maps, the benchmark and the test are unseen);
the research training script (wl_bnn_smile/src/train_cnn.py) is imported and patched at runtime, not edited.
    python train_variant.py clean|low|high|band|half|tile <out_dir> [torch seed] [sigma px] [sigma2 px, band]
clean: no shape noise (NOISE_SIGMA = 0); low / high: the noisy normalised map after a masked Gaussian low-pass (sigma 3 px,
normalised convolution inside the mask) / its complement (map - low-pass, inside the mask).
"""
import sys, os, json, numpy as np, torch
from pathlib import Path as _P; REPO = _P(__file__).resolve().parents[2]
sys.path.insert(0, str(_P(__file__).resolve().parent / "densenet"))   # the DenseNet training snapshot (training/regressors/densenet)
import train_cnn as T
SIG = 3.0
SIG2 = None


_DEN = {}


def masked_lowpass(m, k, sig=None):
    sig = SIG if sig is None else sig
    from scipy.ndimage import gaussian_filter
    key = (sig, hash(k.tobytes()))                       # the mask normalisation depends only on the (flipped) mask: 4 states, cached
    if key not in _DEN:
        _DEN[key] = gaussian_filter(k, sig, mode="constant")
    num = gaussian_filter(m * k, sig, mode="constant")
    return np.where(k > 0, num / np.maximum(_DEN[key], 1e-3), 0.0).astype(np.float32)


def patch(variant):
    if variant == "clean":
        T.NOISE_SIGMA = 0.0
        return
    if variant == "tile":                    # spatial consistency: a random 176 x 176 tile of the strip in training, tile i % 8 in validation
        T.NOISE_SIGMA = float(T.NOISE_SIGMA); orig = T.KappaDataset.__getitem__; TS = T.SHAPE[1]

        def getitem_tile(self, i):
            x, y = orig(self, i); r = np.random.randint(0, T.SHAPE[0] - TS + 1) if self.train else (i % 8) * TS
            return torch.from_numpy(np.ascontiguousarray(x.numpy()[:, r:r + TS]).astype(np.float32)), y
        T.KappaDataset.__getitem__ = getitem_tile
        return
    if variant == "half":                    # spatial split: random top / bottom half of the strip (712 rows) in training, by index parity in validation
        T.NOISE_SIGMA = float(T.NOISE_SIGMA); orig = T.KappaDataset.__getitem__; HH = T.SHAPE[0] // 2

        def getitem_half(self, i):
            x, y = orig(self, i); h = np.random.randint(2) if self.train else i % 2
            return torch.from_numpy(np.ascontiguousarray(x.numpy()[:, h * HH:(h + 1) * HH]).astype(np.float32)), y
        T.KappaDataset.__getitem__ = getitem_half
        return
    T.NOISE_SIGMA = float(T.NOISE_SIGMA)     # NumPy 2 (NEP 50): an np.float64 constant would make the maps float64
    orig = T.KappaDataset.__getitem__

    def getitem(self, i):
        x, y = orig(self, i); m, k = x[0].numpy(), x[1].numpy(); low = masked_lowpass(m, k)
        if variant == "band":                # band-pass: low-pass at SIG minus low-pass at SIG2 (> SIG)
            f = ((low - masked_lowpass(m, k, SIG2)) * k).astype(np.float32)
        else:
            f = low if variant == "low" else ((m - low) * k).astype(np.float32)
        return torch.from_numpy(np.stack([f, k]).astype(np.float32)), y
    T.KappaDataset.__getitem__ = getitem


def argv_from(args_json, out_dir, seed):
    a = json.load(open(args_json)); a.update(out_dir=out_dir, seed=seed, resume="auto"); argv = []
    if os.environ.get("VARIANT_WORKERS"): a["workers"] = int(os.environ["VARIANT_WORKERS"])     # data-loader workers (CPU-bound filters)
    if os.environ.get("VARIANT_EPOCHS"): a["epochs"] = int(os.environ["VARIANT_EPOCHS"])        # shorter schedule (smoke tests)
    for k, v in a.items():
        if v is None or v is False: continue
        argv += [f"--{k}"] if v is True else [f"--{k}", str(v)]
    return argv


if __name__ == "__main__":
    variant, out = sys.argv[1], sys.argv[2]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    if len(sys.argv) > 4: SIG = float(sys.argv[4])      # low / high: Gaussian sigma in px (default 3)
    SIG2 = float(sys.argv[5]) if len(sys.argv) > 5 else None     # band: the larger sigma
    ref = str(REPO / "wlpkg" / "models_configs" / "densenet" / "seed0" / "args.json")   # recipe of DenseNet seed 0
    patch(variant); os.makedirs(out, exist_ok=True); json.dump({"variant": variant, "lowpass_sigma_px": SIG if variant in ("low", "high", "band") else None, "band_sigma2_px": SIG2, "noise_sigma": T.NOISE_SIGMA, "reference_args": ref}, open(os.path.join(out, "variant.json"), "w"))
    sys.argv = ["train_cnn.py"] + argv_from(ref, out, seed); print("argv:", " ".join(sys.argv[1:]), flush=True); T.main()
