"""Robustness edits for a staged Codabench submission (17 Oct): none of them changes the scores.
  - CPU budget = affinity mask capped by a cgroup CPU quota; the OpenMP / BLAS / torch thread pools and the feature step's process
    pools are sized to it (a container limited with --cpus sees every host CPU, and pools sized to those oversubscribe the quota)
  - chunks sized to the free temporary disk space (about 1.6 MB per map in the work directory)
  - a progress line with the projected total time after every chunk
    python harden_model.py <staged submission dir>"""
import sys
from pathlib import Path

CPU = '''import numpy as np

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
    pass'''

MODEL = [
    ('import numpy as np\n\nHERE = Path(os.path.dirname(os.path.abspath(__file__)))', CPU),
    ("CHUNK = 4992              # maps per chunk (a multiple of", "CHUNK = 4992              # maps per chunk at most (fewer if the temporary disk is small, ~1.6 MB per map; a multiple of"),
    ('    def __init__(self):\n        import score',
     '    def __init__(self):\n        import torch\n        torch.set_num_threads(NCPU)\n        import score'),
    ('        _log(f"null tables loaded:',
     '        _log(f"CPU budget {NCPU} (os.cpu_count {os.cpu_count()}, affinity {len(os.sched_getaffinity(0))}); torch threads "\n'
     '             f"{torch.get_num_threads()}; GPU {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}")\n'
     '        _log(f"null tables loaded:'),
    ('        size = int(os.environ.get("WL_CHUNK", str(CHUNK)))\n'
     '        scores = np.concatenate([self._chunk(test_data[s:s + size], s) for s in range(0, n, size)])',
     '        free = shutil.disk_usage(os.environ.get("WL_WORK_ROOT") or tempfile.gettempdir()).free\n'
     '        size = int(os.environ.get("WL_CHUNK", str(max(64, min(CHUNK, int(0.5 * free / 1.6e6) // 64 * 64)))))\n'
     '        _log(f"{n} maps in chunks of {size} ({free / 1e9:.0f} GB free in the temporary directory)")\n'
     '        out = []\n'
     '        for s in range(0, n, size):\n'
     '            out.append(self._chunk(test_data[s:s + size], s)); done = min(n, s + size); el = time.time() - t0\n'
     '            _log(f"progress: {done} / {n} maps in {el / 3600:.2f} h; projected total {el / done * n / 3600:.2f} h")\n'
     '        scores = np.concatenate(out)'),
]

FEATURES = [
    ("sigma=88, workers=16):", "sigma=88, workers=None):"),
    ("    with Pool(workers) as pool:\n        kL",
     '    workers = workers or int(os.environ.get("WL_WORKERS", "16"))\n    with Pool(workers) as pool:\n        kL'),
    ("def edge_mean(latent_file, mask, workers=16, chunk=2000):", "def edge_mean(latent_file, mask, workers=None, chunk=2000):"),
    ("    edge = np.stack(", '    workers = workers or int(os.environ.get("WL_WORKERS", "16"))\n    edge = np.stack('),
]


def patch(path, subs):
    s = path.read_text()
    for a, b in subs:
        if b in s:                          # already applied (the repository's wlpkg/pipeline/features.py is the patched version)
            continue
        assert s.count(a) == 1, (path, a[:60]); s = s.replace(a, b)
    path.write_text(s)


def main(st):
    st = Path(st); patch(st / "model.py", MODEL); patch(st / "wlpkg" / "pipeline" / "features.py", FEATURES)
    print(f"{st}: hardened model.py and wlpkg/pipeline/features.py")


if __name__ == "__main__":
    main(sys.argv[1])
