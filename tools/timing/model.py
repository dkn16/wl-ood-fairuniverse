"""
Timing submission (not a method): runs the light pipeline (light_model.py + wlpkg/, bf16 GroupNorm, AB2 3 / 6 / 5 steps) on the first
N1 and then the first N2 test maps, timing every stage. The difference of the two runs gives each stage's cost per map and its fixed
cost per chunk (model loading, CUDA start-up), from which the full-run time is projected for this and the other light variants
(network cost per evaluation and map, measured per flow). Then returns dummy scores (the first pixel of each map).
"""
import os
import sys
import time
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import light_model as LM            # the G_365 submission's model.py (sets the environment, thread budget, flow settings)

N1, N2 = 32, 160
MEASURED = {k: int(ck[ck.index("--steps") + 1]) for k, _, _, ck in LM.FLOWS}          # steps per flow in this package
VARIANTS = {"G_477": {"B": 4, "A": 7, "C": 7}, "G_365": {"B": 3, "A": 6, "C": 5}, "G_255": {"B": 2, "A": 5, "C": 5}}
T0 = time.time()


def log(msg):
    line = f"[timing {time.strftime('%H:%M:%S')} | +{(time.time() - T0) / 60:5.1f} min] {msg}"
    print(line, flush=True); print(line, file=sys.stderr, flush=True)


class Model:
    def __init__(self):
        t = time.time(); self.m = LM.Model(); self.t_init = time.time() - t
        log(f"light model initialised in {self.t_init:.0f} s; flow steps in this package {MEASURED}")

    def _run(self, chunk):
        """One chunk through every stage of LM.Model._chunk, timed per stage."""
        import regressors, features, score
        T = {}; work = Path(tempfile.mkdtemp(prefix="wl_timing_"))
        try:
            t = time.time(); maps = work / "maps.npy"; np.save(maps, np.ascontiguousarray(np.asarray(chunk), dtype=np.float16))
            flat = np.load(maps, mmap_mode="r"); T["write maps"] = time.time() - t
            t = time.time(); regressors.run(flat, work, gpu=0, log=lambda *a: None); T["regressors"] = time.time() - t
            t = time.time(); regressors.split_run(flat, work, gpu=0, log=lambda *a: None); T["split regressors"] = time.time() - t
            env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(LM.PIPE), str(LM.VENDOR)]))
            for key, run, cond, ckpt in LM.FLOWS:
                out = work / f"latent_{key}.npz"
                cmd = [sys.executable, str(LM.PIPE / "compute_latent_ps.py"), "--name", run, "--split", "file", "--maps", str(maps),
                       "--cond_file", str(work / cond), "--out", str(out), "--eps_seed", str(LM.EPS_SEED)] + ckpt
                t = time.time(); r = subprocess.run(cmd, env=env, cwd=str(LM.PKG), stdout=subprocess.DEVNULL); T[f"flow {key}"] = time.time() - t
                if r.returncode != 0 or not out.exists():
                    raise RuntimeError(f"flow {key} failed (exit code {r.returncode})")
            t = time.time(); features.compute(flat, work, None, log=lambda *a: None); features.extend(work, log=lambda *a: None)
            T["features"] = time.time() - t
            t = time.time(); _, s, _ = score.score(self.m.null, score.load(work / "features.npz")); T["score"] = time.time() - t
            assert np.isfinite(s).all()
            return T
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def predict(self, test_data):
        n = len(test_data); runs = {}
        for k in (N1, N2):
            t = time.time(); runs[k] = self._run(test_data[:k])
            log(f"{k} maps: {time.time() - t:.0f} s; " + ", ".join(f"{s} {v:.0f} s" for s, v in runs[k].items()))
        chunk = LM.CHUNK; nch = -(-n // chunk)
        slope = {s: (runs[N2][s] - runs[N1][s]) / (N2 - N1) for s in runs[N1]}
        fixed = {s: max(0.0, runs[N1][s] - slope[s] * N1) for s in runs[N1]}
        log(f"per stage, for {n} maps in {nch} chunk(s) of up to {chunk}: seconds per map / fixed seconds per chunk / projected minutes")
        for s in slope:
            log(f"  {s:>18s}: {slope[s]:7.3f} s/map   {fixed[s]:6.0f} s   {(slope[s] * n + fixed[s] * nch) / 60:7.1f} min")
        other = sum(slope[s] * n + fixed[s] * nch for s in slope if not s.startswith("flow")) + self.t_init
        nfe = {k: slope[f"flow {k}"] / MEASURED[k] for k in MEASURED}
        log("network cost per evaluation and map: " + ", ".join(f"{k} {v * 1e3:.0f} ms" for k, v in nfe.items()))
        for v, st in VARIANTS.items():
            fl = sum(nfe[k] * st[k] * n + fixed[f"flow {k}"] * nch for k in st)
            log(f"projected total for {v} (B/A/C steps {st['B']}/{st['A']}/{st['C']}, {sum(st.values())} evaluations): "
                f"{(fl + other) / 3600:.2f} h (flows {fl / 3600:.2f} h, everything else {other / 3600:.2f} h)")
        log(f"returning {n} dummy scores")
        return np.asarray(test_data[:, 0], dtype=np.float64)
