"""
FAIR Universe Weak Lensing Challenge, Phase 2 final submission: flow-matching latent statistics for OoD detection.

Ingestion contract: ``Model()`` loads nothing heavy; ``Model().predict(test_data)`` takes the (N, 132019) float16 array of
observed pixels and returns N OoD scores (larger = more likely OoD). Each score depends only on its own map and on the bundled
in-distribution null tables: no information is shared between test samples (no transductive step, no test-set calibration).

Pipeline (bundled package ``wlpkg/``, documented in ``wlpkg/README.md``):
  1. regressors: DenseNet ensemble (4 seeds x 4 flips) -> (Om, S8, T_AGN, f0) and predicted covariance; BNN ensemble -> (Om, S8)
     and epistemic variance; low-pass / high-pass DenseNets -> split-information difference
  2. three conditional flow-matching models on 20 fixed 88 x 88 blocks per map (reverse probability-flow ODE):
     B nuisance flow, A cosmology-only flow, C clean-signal flow (observation as its interpolant at t = 0.522)
  3. features: latent power spectrum / ||z||^2/n / one-point PDF (clean flow), phase statistics, scattering, coupling slope,
     mask-edge mean (nuisance flow), ||z||^2/n (cosmology flow), large-scale map power
  4. score: twelve statistics, each with an empirical p-value against the bundled null tables (simulated in-distribution maps
     processed by this same pipeline), combined by Fisher's method (WL_STATS=final_c, WL_AMP_ORDER=3)

Runtime is dominated by the three ODE integrations (about 25 GPU-seconds per map on an A100).
"""
import os
import sys
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
PKG = HERE / "wlpkg"
PIPE = PKG / "pipeline"
VENDOR = PKG / "vendor"

# configuration of the submitted method (the package defaults, set explicitly)
os.environ["FM_DATA_DIR"] = str(PKG / "data")
os.environ["FM_RUNS_DIR"] = str(PKG / "models")
os.environ["FM_BLOCKS"] = "20"
os.environ["WL_STATS"] = "final_c"
os.environ["WL_AMP_ORDER"] = "3"
os.environ.setdefault("WL_COMBINE", "fisher")
for p in (str(PIPE), str(VENDOR), str(PKG)):
    if p not in sys.path:
        sys.path.insert(0, p)

# the three flows of the final method: (run directory, conditioning file, checkpoint / integration arguments)
CKPT = ["--ckpt", "raw_step60000.pt", "--weights", "raw", "--steps", "100", "--method", "midpoint", "--logdet", "0"]
CKPT_C = ["--ckpt", "ema_step60000.pt", "--weights", "ema", "--xt_from_obs", "--t_start", "0.522", "--steps", "50",
          "--method", "midpoint", "--logdet", "0"]
EPS_SEED = 3_000_000      # compute_latent_ps default start-noise seed base
CHUNK = 4992              # maps per chunk (a multiple of the regressor batch, 64, and of the flow batch, 4): bounds the feature-step
                          # memory to ~5 GB; the scores do not depend on the chunking
FLOWS = (("B", "fm_cond4_xpred_v1", "cond_dn4ens.npy", CKPT),
         ("A", "fm_cond_xpred_v2", "cond_bnn.npy", CKPT),
         ("C", "fm_cond4_xpred_clean_v1", "cond_dn4ens.npy", CKPT_C))


def _log(msg):
    print(f"[wl-ood {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Model:
    def __init__(self):
        import score
        self.null = score.load(PKG / "null" / "features.npz")
        assert (PKG / "null" / "si_null.npz").exists(), "missing null/si_null.npz"
        _log(f"null tables loaded: {len(self.null['B_z2'])} maps; statistics {score.STATS}; amplitude fit order {score.AMP_ORDER}")

    def _flows(self, maps, work, first):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(PIPE), str(VENDOR)]))
        for key, run, cond, ckpt in FLOWS:
            out = work / f"latent_{key}.npz"
            # start-noise seed of map n = 3,000,000 + its index in test_data, as in an unchunked run
            cmd = [sys.executable, str(PIPE / "compute_latent_ps.py"), "--name", run, "--split", "file", "--maps", str(maps),
                   "--cond_file", str(work / cond), "--out", str(out), "--eps_seed", str(EPS_SEED + first)] + ckpt
            _log(f"flow {key} ({run})")
            r = subprocess.run(cmd, env=env, cwd=str(PKG))
            if r.returncode != 0 or not out.exists():
                raise RuntimeError(f"flow {key} failed (exit code {r.returncode})")

    def _chunk(self, chunk, first):
        """Scores of one chunk of maps (each map is scored independently; chunking only bounds the memory of the feature step)."""
        import regressors, features, score
        work = Path(tempfile.mkdtemp(prefix=f"wl_ood_{first:07d}_", dir=os.environ.get("WL_WORK_ROOT")))
        try:
            maps = work / "maps.npy"
            np.save(maps, np.ascontiguousarray(np.asarray(chunk), dtype=np.float16))
            flat = np.load(maps, mmap_mode="r")
            _log(f"maps {first}-{first + len(flat) - 1}; work directory {work}")
            regressors.run(flat, work, gpu=0, log=_log)
            regressors.split_run(flat, work, gpu=0, log=_log)
            self._flows(maps, work, first)
            features.compute(flat, work, None, log=_log)
            features.extend(work, log=_log)
            _, scores, _ = score.score(self.null, score.load(work / "features.npz"))
            return np.asarray(scores, dtype=np.float64)
        finally:
            if os.environ.get("WL_KEEP_WORK", "0") != "1":
                shutil.rmtree(work, ignore_errors=True)

    def predict(self, test_data):
        t0 = time.time(); n = len(test_data)
        size = int(os.environ.get("WL_CHUNK", str(CHUNK)))
        scores = np.concatenate([self._chunk(test_data[s:s + size], s) for s in range(0, n, size)])
        assert scores.shape == (n,) and np.isfinite(scores).all(), "non-finite or misshaped scores"
        _log(f"done: {n} scores in {(time.time() - t0) / 3600:.2f} h")
        return scores
