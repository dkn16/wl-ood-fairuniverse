"""
Inference of the DenseNet variants (train_variant.py) on the null (2,020 clean held-out maps, noise seeds 2_000_000 + n), the
synthetic benchmark and the public test. clean*: on the clean flow's denoised prediction x̂ (20 blocks stitched, overlaps averaged,
the 1.8 % of observed pixels outside the blocks left at 0 -- the same for every map); low* / high*: on the masked low-pass / its
complement of the noisy map (as in training). 4 flip views averaged; physical mean (N, 4) and covariance (N, 4, 4).
    python variant_infer.py <variant_dir> [--gpu 0] [--limit n]   -> <variant_dir>/infer.npz
"""
import argparse, json, os, sys, time, numpy as np
from pathlib import Path
PKG = Path(os.environ.get("WL_PKG", str(Path(__file__).resolve().parents[2] / "wlpkg"))); sys.path.insert(0, str(PKG / "pipeline"))
import regressors as RG
import fm_common as C
DN = C.RUNS_DIR + "/fm_cond4_xpred_clean_v1/denoise/"
O_OUT = os.environ.get("WL_VARIANT_OUT", "/pscratch/sd/d/dkn16/fair_universe_wl/bnn_runs/variants_261009/custom")   # custom-map outputs (also for the read-only package seed-0 model)


def masked_lowpass(m, k, den, sig):
    from scipy.ndimage import gaussian_filter
    return np.where(k > 0, gaussian_filter(m * k, sig, mode="constant") / np.maximum(den, 1e-3), 0.0).astype(np.float32)


def stitched(split, mask, limit):
    d = np.load(DN + f"dn_{split}.npz"); xh, grid = d["xhat"], d["grid"]; n = limit or len(xh); out = np.zeros((n, int(mask.sum())), np.float32)
    for i in range(n):
        acc = np.zeros(C.SHAPE, np.float32); cnt = np.zeros(C.SHAPE, np.float32)
        for g, (r, c) in enumerate(grid):
            acc[r:r + 88, c:c + 88] += xh[i, g].astype(np.float32); cnt[r:r + 88, c:c + 88] += 1
        out[i] = (np.where(cnt > 0, acc / np.maximum(cnt, 1), 0) * C.MAP_STD)[mask]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("vdir"); ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--batch", type=int, default=64); ap.add_argument("--maps"); ap.add_argument("--noise_seed_base", type=int); ap.add_argument("--tag", default="custom"); a = ap.parse_args()
    torch = RG.torch_setup(); sys.path.insert(0, str(PKG / "pipeline" / "densenet")); from train_cnn import build_model
    vd = Path(a.vdir); var = json.loads((vd / "variant.json").read_text()) if (vd / "variant.json").exists() else {"variant": "full"}; cfg = json.loads((vd / "args.json").read_text()); norm = json.loads((vd / "norm.json").read_text())
    dev = torch.device(f"cuda:{a.gpu}"); model = build_model(cfg).eval(); model.load_state_dict(torch.load(vd / "best_model.pt", map_location="cpu", weights_only=True), strict=True); model.to(dev)
    mask = RG.load_mask(); kf = mask.astype(np.float32); res = {}; t0 = time.time(); L = a.limit or None
    if var["variant"] not in ("clean", "full"):
        from scipy.ndimage import gaussian_filter
        den = gaussian_filter(kf, var["lowpass_sigma_px"], mode="constant")
    for split in ((a.tag,) if a.maps else ("holdout", "bench", "test")):
        if a.maps:
            assert var["variant"] != "clean"; flat = np.asarray(np.load(a.maps, mmap_mode="r")[:L], np.float32)
            flat = RG.noisy(flat, a.noise_seed_base) if a.noise_seed_base is not None else flat
        elif var["variant"] == "clean":
            flat = stitched(split, mask, a.limit)
        else:
            flat = {"holdout": lambda: RG.noisy(np.load(PKG / "null/heldout_maps.npy", mmap_mode="r")[:L], 2_000_000),
                    "bench": lambda: np.asarray(np.load(PKG / "work/bench/maps.npy", mmap_mode="r")[:L], np.float32),
                    "test": lambda: np.asarray(np.load(C.DATA_DIR + "/" + C.TEST_FILE, mmap_mode="r")[:L], np.float32)}[split]()
        N = len(flat); mean = np.zeros((4, N, 4)); cov = np.zeros((4, N, 4, 4))
        for s in range(0, N, a.batch):
            x = RG.make_input(flat[s:s + a.batch], mask, norm["map_std"], "identity")
            if var["variant"] in ("low", "high"):
                for j in range(len(x)):
                    low = masked_lowpass(x[j, 0], kf, den, var["lowpass_sigma_px"]); x[j, 0] = low if var["variant"] == "low" else (x[j, 0] - low) * kf
            for v, view in enumerate(RG.VIEWS):
                xv = x[:, :, :, ::-1] if view in ("horizontal", "both") else x
                xv = xv[:, :, ::-1, :] if view in ("vertical", "both") else xv
                with torch.inference_mode():
                    m, c = RG.densenet_physical(model(torch.from_numpy(np.ascontiguousarray(xv)).to(dev)), norm)
                mean[v, s:s + a.batch], cov[v, s:s + a.batch] = m, c
        res[f"{split}_mean"], res[f"{split}_cov"] = mean.mean(0), cov.mean(0); print(f"  {vd.name} {split}: {N} maps ({time.time() - t0:.0f}s)", flush=True)
    outdir = Path(O_OUT) / vd.name if a.maps else vd; outdir.mkdir(parents=True, exist_ok=True)
    np.savez(outdir / (f"infer_{a.tag}.npz" if a.maps else ("infer.npz" if not a.limit else "infer_smoke.npz")), **res)


if __name__ == "__main__":
    main()
