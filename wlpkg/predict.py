#!/usr/bin/env python
"""
OoD scores for a set of convergence maps (FAIR Universe Weak Lensing Challenge, Phase 2, OoD task).

    python predict.py --maps <flat maps .npy (N, 132019)> --out result.json [--work <dir>] [--gpus 4]

Input: the challenge's map format, an array (N, n_observed) of the observed pixels of each 1424 x 176 map (float16/32) under
the survey mask data/WIDE12H_bin2_2arcmin_mask.npy. Output: result.json = {"ood_scores": [...]}, one score per map, higher =
more anomalous. Each score depends on that map and on the trained models / null tables of this package only.

Steps (all in <work>, resumable):
  1. regressors.py   DenseNet (4 seeds x 4 flips) and BNN ensemble (4 members) predictions       -> conditioning.npz
  2. compute_latent_ps.py (torchrun over the GPUs), twice: nuisance flow conditioned on the DenseNet (Om, S8, T_AGN, f0),
     cosmology-only flow conditioned on the BNN (Om, S8); 20 masked 88x88 blocks per map, reverse ODE   -> latent_B.npz, latent_A.npz
  3. features.py     latent PS, ||z||^2/n, PDF, phase, scattering; large-scale map PS           -> features.npz
  4. score.py        nine statistics calibrated on null/features.npz, Fisher combination        -> result.json

--null_mode (building the null tables from the 2,020 held-out simulations): shape noise is added with the research
pipeline's seeds (2_000_000 + index) and the nuisance flow is conditioned on the seed-0 DenseNet (the only member that did not
train on those skies). Cost: about 2.7 s per map on 4 A100s (the flows dominate).
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent; PIPE = ROOT / "pipeline"
os.environ.setdefault("FM_DATA_DIR", str(ROOT / "data")); os.environ.setdefault("FM_RUNS_DIR", str(ROOT / "models")); os.environ.setdefault("FM_BLOCKS", "20")
sys.path.insert(0, str(PIPE))
CKPT = ["--ckpt", "raw_step60000.pt", "--weights", "raw", "--steps", "100", "--method", "midpoint", "--logdet", "0"]
# C: the clean-signal flow (trained on noiseless blocks); the observation is its interpolant at t = 1 / (1 + sigma_n / MAP_STD) = 0.522,
# integrated to the noise end in 50 midpoint steps (no start noise: x_t = 0.522 x_obs)
CKPT_C = ["--ckpt", "ema_step60000.pt", "--weights", "ema", "--xt_from_obs", "--t_start", "0.522", "--steps", "50", "--method", "midpoint", "--logdet", "0"]
FLOWS = {"B": ("fm_cond4_xpred_v1", "cond_dn4ens.npy", CKPT), "A": ("fm_cond_xpred_v2", "cond_bnn.npy", CKPT), "C": ("fm_cond4_xpred_clean_v1", "cond_dn4ens.npy", CKPT_C)}
# D: the clean-signal cosmology-only flow (10 Oct), conditioned on the BNN (Om, S8) like A; used only if its model is in models/
if (ROOT / "models" / "fm_cond_xpred_clean_v1").exists():
    FLOWS["D"] = ("fm_cond_xpred_clean_v1", "cond_bnn.npy", CKPT_C)
# U: the unconditional x-prediction flow (10 Oct; leaderboard 0.7409 -> ~0.749 with its ||z||^2/n), 20 blocks like the others,
# no conditioning; used only if its model is in models/
if (ROOT / "models" / "fm_uncond_xpred_v1").exists():
    FLOWS["U"] = ("fm_uncond_xpred_v1", None, CKPT)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def flows(maps, work, gpus, noise_seed_base, null_mode):
    import torch
    n = min(gpus, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    for key, spec in FLOWS.items():
        (run, cond, ckpt), extra_env = spec[:3], (spec[3] if len(spec) > 3 else {})
        out = work / f"latent_{key}.npz"
        if key in ("B", "C") and null_mode:
            cond = "cond_dn0.npy"
        cmd = ["torchrun", "--standalone", f"--nproc_per_node={n}", str(PIPE / "compute_latent_ps.py"), "--name", run, "--split", "file", "--maps", str(maps)] \
            + (["--cond_file", str(work / cond)] if cond else []) + ["--out", str(out)] + ckpt
        if noise_seed_base is not None:
            cmd += ["--noise_seed_base", str(noise_seed_base)]
        log(f"flow {key}: " + " ".join(cmd[4:]))
        env = dict(os.environ, PYTHONPATH=str(PIPE), **extra_env); r = subprocess.run(cmd, env=env)
        if r.returncode != 0 or not out.exists():
            raise RuntimeError(f"flow {key} failed")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--maps", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=None); ap.add_argument("--gpus", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--null_mode", action="store_true"); ap.add_argument("--noise_seed_base", type=int, default=None)
    ap.add_argument("--null", default=str(ROOT / "null" / "features.npz")); a = ap.parse_args()
    maps = Path(a.maps).resolve(); work = Path(a.work or (ROOT / "work" / maps.stem)).resolve(); work.mkdir(parents=True, exist_ok=True); t0 = time.time()
    flat = np.load(maps, mmap_mode="r")
    if a.limit:
        sub = work / f"maps_first{a.limit}.npy"; np.save(sub, np.asarray(flat[: a.limit])); maps = sub; flat = np.load(maps, mmap_mode="r")
    noise = a.noise_seed_base if a.noise_seed_base is not None else (2_000_000 if a.null_mode else None)
    log(f"{len(flat)} maps from {maps}; work dir {work}; null_mode={a.null_mode}, noise_seed_base={noise}")
    import regressors, features, score
    if not (work / "conditioning.npz").exists():
        log("regressors"); regressors.run(regressors.noisy(flat, noise) if noise is not None else flat, work, gpu=0, log=log)
    if not (work / "split.npz").exists():
        log("split-information regressors"); regressors.split_run(regressors.noisy(flat, noise) if noise is not None else flat, work, gpu=0, log=log)
    flows(maps, work, a.gpus, noise, a.null_mode)
    if not (work / "features.npz").exists():
        log("features"); features.compute(flat, work, noise, log=log)
    features.extend(work, log=log)                       # C_z2 (clean flow) and SI (split regressors), added to features.npz if missing
    if a.null_mode:
        log(f"null features written to {work / 'features.npz'} ({time.time() - t0:.0f}s); copy them to null/features.npz"); return
    Fn, Fx = score.load(a.null), score.load(work / "features.npz"); sn, sx, _ = score.score(Fn, Fx); assert np.isfinite(sx).all() and len(sx) == len(flat)
    json.dump({"ood_scores": [float(v) for v in sx]}, open(a.out, "w"))
    thr = np.quantile(sn, [0.99, 0.95]); log(f"wrote {a.out}: {len(sx)} scores ({time.time() - t0:.0f}s); fraction above the null's 99th / 95th percentile: {(sx > thr[0]).mean():.3f} / {(sx > thr[1]).mean():.3f}")


if __name__ == "__main__":
    main()
