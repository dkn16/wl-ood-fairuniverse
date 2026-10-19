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
  4. score: fourteen statistics (the twelve + the clean unconditional flow's ||z||^2/n + the nuisance flow's latent PDF), each with an empirical p-value against the bundled null tables (simulated in-distribution maps
     processed by this same pipeline), combined by Fisher's method (WL_STATS=final_cu, WL_AMP_ORDER=3, WL_U_ORDER=4)

Light version: AB2 integration in 4 / 7 / 7 steps (B ab2 / A ab2 / C ab2) + 2 (U ab2), 20 network evaluations per map; about
1.3 GPU-seconds per map on an A100 including the regressors and features (10,000 maps: about 3.5 h).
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


def _cpu_budget():
    """CPUs this process may use: the affinity mask, capped by a cgroup CPU quota. A container limited with --cpus sees every host
    CPU in os.cpu_count() and in its affinity mask, and thread pools sized to those oversubscribe the quota many times over."""
    n = len(os.sched_getaffinity(0))
    try:
        q, per = open("/sys/fs/cgroup/cpu.max").read().split()[:2]                          # cgroup v2
        if q != "max":
            n = min(n, int(q) // int(per))
    except Exception:
        pass
    try:
        q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())                         # cgroup v1
        if q > 0:
            n = min(n, q // int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read()))
    except Exception:
        pass
    return max(1, n)


# thread pools sized to the CPU budget, in this process (OpenBLAS was already loaded by the ingestion program's numpy import, hence
# threadpoolctl; torch reads OMP_NUM_THREADS when it is imported) and in the flow subprocesses (environment); the scores do not
# depend on the thread counts
NCPU = int(os.environ.get("WL_CPUS", _cpu_budget()))
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "WL_WORKERS"):
    os.environ[_k] = str(NCPU)
try:
    from threadpoolctl import threadpool_limits
    threadpool_limits(NCPU)
except Exception:
    pass
PKG = HERE / "wlpkg"
PIPE = PKG / "pipeline"
VENDOR = PKG / "vendor"

# configuration of the submitted method (the package defaults, set explicitly)
os.environ["FM_DATA_DIR"] = str(PKG / "data")
os.environ["FM_RUNS_DIR"] = str(PKG / "models")
os.environ["FM_BLOCKS"] = "20"
os.environ["FM_GN_BF16"] = "1"         # flows: GroupNorm on bf16 activations (fm_common.groupnorm_bf16), as in the null tables
os.environ["WL_STATS"] = "final_cu"       # final_c + U:z2 (clean unconditional flow) + B:pdf
os.environ["WL_U_ORDER"] = "4"
os.environ["WL_AMP_ORDER"] = "3"
os.environ.setdefault("WL_COMBINE", "fisher")
for p in (str(PIPE), str(VENDOR), str(PKG)):
    if p not in sys.path:
        sys.path.insert(0, p)

# the three flows of the final method: (run directory, conditioning file, checkpoint / integration arguments). Light version: each
# reverse ODE is integrated with the second-order Adams-Bashforth rule (one network evaluation per step; fm_common.integrate) in
# 4 / 7 / 7 steps instead of 100 / 100 / 50 midpoint steps; the bundled null tables were computed with the same integrator
CKPT_B = ["--ckpt", "raw_step60000.pt", "--weights", "raw", "--steps", "4", "--method", "ab2", "--logdet", "0"]
CKPT_A = ["--ckpt", "raw_step60000.pt", "--weights", "raw", "--steps", "7", "--method", "ab2", "--logdet", "0"]
CKPT_C = ["--ckpt", "ema_step60000.pt", "--weights", "ema", "--xt_from_obs", "--t_start", "0.522", "--steps", "7", "--method", "ab2",
          "--logdet", "0"]
EPS_SEED = 3_000_000      # compute_latent_ps default start-noise seed base
CHUNK = 4992              # maps per chunk at most (fewer if the temporary disk is small, ~1.6 MB per map; a multiple of the regressor batch, 64, and of the flow batch, 4): bounds the feature-step
                          # memory to ~5 GB; the scores do not depend on the chunking
CKPT_U = ["--ckpt", "ema_step60000.pt", "--weights", "ema", "--xt_from_obs", "--t_start", "0.522", "--steps", "2", "--method", "ab2",
          "--logdet", "0"]
FLOWS = (("B", "fm_cond4_xpred_v1", "cond_dn4ens.npy", CKPT_B),
         ("A", "fm_cond_xpred_v2", "cond_bnn.npy", CKPT_A),
         ("C", "fm_cond4_xpred_clean_v1", "cond_dn4ens.npy", CKPT_C),
         ("U", "fm_uncond_xpred_clean_v1", None, CKPT_U))


def _log(msg):
    print(f"[wl-ood {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Model:
    def __init__(self):
        import torch
        torch.set_num_threads(NCPU)
        import score
        self.null = score.load(PKG / "null" / "features.npz")
        assert (PKG / "null" / "si_null.npz").exists(), "missing null/si_null.npz"
        assert (PKG / "null" / "u_null.npz").exists(), "missing null/u_null.npz"
        _log(f"CPU budget {NCPU} (os.cpu_count {os.cpu_count()}, affinity {len(os.sched_getaffinity(0))}); torch threads "
             f"{torch.get_num_threads()}; GPU {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}")
        _log(f"null tables loaded: {len(self.null['B_z2'])} maps; statistics {score.STATS}; amplitude fit order {score.AMP_ORDER}")

    def _flows(self, maps, work, first):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(PIPE), str(VENDOR)]))
        for key, run, cond, ckpt in FLOWS:
            out = work / f"latent_{key}.npz"
            # start-noise seed of map n = 3,000,000 + its index in test_data, as in an unchunked run
            cmd = [sys.executable, str(PIPE / "compute_latent_ps.py"), "--name", run, "--split", "file", "--maps", str(maps),
                   *(["--cond_file", str(work / cond)] if cond else []), "--out", str(out), "--eps_seed", str(EPS_SEED + first)] + ckpt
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
        free = shutil.disk_usage(os.environ.get("WL_WORK_ROOT") or tempfile.gettempdir()).free
        size = int(os.environ.get("WL_CHUNK", str(max(64, min(CHUNK, int(0.5 * free / 1.6e6) // 64 * 64)))))
        _log(f"{n} maps in chunks of {size} ({free / 1e9:.0f} GB free in the temporary directory)")
        out = []
        for s in range(0, n, size):
            out.append(self._chunk(test_data[s:s + size], s)); done = min(n, s + size); el = time.time() - t0
            _log(f"progress: {done} / {n} maps in {el / 3600:.2f} h; projected total {el / done * n / 3600:.2f} h")
        scores = np.concatenate(out)
        assert scores.shape == (n,) and np.isfinite(scores).all(), "non-finite or misshaped scores"
        _log(f"done: {n} scores in {(time.time() - t0) / 3600:.2f} h")
        return scores
