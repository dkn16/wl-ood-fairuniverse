"""
Diagnostic submission (not a method): reports the evaluation environment and a small GPU / CPU benchmark, then waits SLEEP_HOURS
(heartbeat line every minute, to see how long a submission may run), then returns dummy scores (the first pixel of each map, as in
the organisers' sample submission). Every line goes to both stdout and stderr.
"""
import os
import sys
import time
import shutil
import tempfile

import numpy as np

SLEEP_HOURS = 0.0
T0 = time.time()


def log(msg):
    line = f"[probe {time.strftime('%Y-%m-%d %H:%M:%S')} | +{(time.time() - T0) / 60:6.1f} min] {msg}"
    print(line, flush=True); print(line, file=sys.stderr, flush=True)


def _read(path):
    try:
        return open(path).read().strip()
    except Exception as e:
        return f"n/a ({type(e).__name__})"


def environment(test_data):
    log(f"python {sys.version.split()[0]}, numpy {np.__version__}, executable {sys.executable}, cwd {os.getcwd()}")
    log(f"test_data: shape {test_data.shape}, dtype {test_data.dtype}, type {type(test_data).__name__}, "
        f"file {getattr(test_data, 'filename', None)}, writeable {test_data.flags.writeable}")
    try:
        aff = len(os.sched_getaffinity(0))
    except Exception:
        aff = None
    log(f"CPU: os.cpu_count {os.cpu_count()}, affinity {aff}, cgroup cpu.max {_read('/sys/fs/cgroup/cpu.max')}, "
        f"cfs_quota_us {_read('/sys/fs/cgroup/cpu/cpu.cfs_quota_us')}, cfs_period_us {_read('/sys/fs/cgroup/cpu/cpu.cfs_period_us')}")
    mem = {l.split(":")[0]: l.split(":")[1].strip() for l in _read("/proc/meminfo").splitlines()[:3] if ":" in l}
    log(f"memory: {mem}, cgroup memory.max {_read('/sys/fs/cgroup/memory.max')}, "
        f"limit_in_bytes {_read('/sys/fs/cgroup/memory/memory.limit_in_bytes')}")
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (here, tempfile.gettempdir(), "/tmp", "/dev/shm", "/app/output", os.getcwd()):
        try:
            u = shutil.disk_usage(d); w = os.access(d, os.W_OK)
            log(f"disk {d}: total {u.total / 1e9:.1f} GB, free {u.free / 1e9:.1f} GB, writable {w}")
        except Exception as e:
            log(f"disk {d}: n/a ({type(e).__name__})")
    log("env: " + ", ".join(f"{k}={os.environ.get(k)}" for k in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "OMP_NUM_THREADS",
                                                                 "MKL_NUM_THREADS", "TMPDIR", "HOME", "PYTHONPATH")))
    try:
        from threadpoolctl import threadpool_info
        log("BLAS / OpenMP pools: " + "; ".join(f"{p.get('internal_api')} {p.get('num_threads')} threads" for p in threadpool_info()))
    except Exception as e:
        log(f"threadpoolctl: n/a ({type(e).__name__})")


def benchmark():
    try:
        import torch
        log(f"torch {torch.__version__}, CUDA available {torch.cuda.is_available()}, torch threads {torch.get_num_threads()}")
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            log(f"GPU: {p.name}, {p.total_memory / 1e9:.1f} GB, {torch.cuda.device_count()} device(s)")
            # bf16 3x3 convolutions on 80 blocks of 88 x 88 (the size of one flow batch), as a proxy of the UNet cost
            x = torch.randn(80, 128, 88, 88, device="cuda"); conv = torch.nn.Conv2d(128, 128, 3, padding=1).cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(5): conv(x)
                torch.cuda.synchronize(); t = time.time()
                for _ in range(50): conv(x)
                torch.cuda.synchronize(); dt = (time.time() - t) / 50
            log(f"GPU benchmark: bf16 conv 80x128x88x88 3x3: {dt * 1e3:.2f} ms ({2 * 80 * 128 * 128 * 9 * 88 * 88 / dt / 1e12:.1f} TFLOP/s)")
    except Exception as e:
        log(f"torch benchmark failed: {type(e).__name__}: {e}")
    try:
        from scipy import ndimage
        m = np.random.default_rng(0).standard_normal((1424, 176)).astype(np.float32); t = time.time()
        for _ in range(50): ndimage.gaussian_filter(m, 3)
        dt1 = (time.time() - t) / 50
        a = np.random.default_rng(1).standard_normal((2000, 2000)); t = time.time()
        for _ in range(5): a @ a
        dt2 = (time.time() - t) / 5
        log(f"CPU benchmark: gaussian_filter 1424x176 sigma 3: {dt1 * 1e3:.1f} ms; float64 matmul 2000^2: {dt2 * 1e3:.0f} ms")
    except Exception as e:
        log(f"CPU benchmark failed: {type(e).__name__}: {e}")


class Model:
    def __init__(self):
        log(f"Model() constructed; SLEEP_HOURS = {SLEEP_HOURS}")

    def predict(self, test_data):
        environment(test_data); benchmark()
        end = T0 + SLEEP_HOURS * 3600
        while time.time() < end:
            log(f"heartbeat: alive, {(time.time() - T0) / 3600:.2f} h elapsed of {SLEEP_HOURS} h")
            time.sleep(max(0.0, min(60.0, end - time.time())))
        log(f"returning {len(test_data)} dummy scores after {(time.time() - T0) / 3600:.2f} h")
        return np.asarray(test_data[:, 0], dtype=np.float64)
