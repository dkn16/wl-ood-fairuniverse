"""Steady-state throughput of one flow network evaluation (17 Oct): bf16 autocast (submission) vs the whole network in fp16 / bf16
(no autocast casts) vs torch.compile (kernel fusion). Same 4-map (80-block) batches; outputs compared with the baseline."""
import sys, time, copy, torch, numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "wlpkg", "pipeline"))   # needs FM_RUNS_DIR (models) and FM_DATA_DIR (mask)
import fm_common as C
from compute_latent_ps import load_run
dev = torch.device("cuda"); run, cfg, base, use_cond, ckpt = load_run("fm_cond4_xpred_v1", "raw_step60000.pt", dev, "raw"); base.eval()
mask = torch.from_numpy(C.load_mask().astype(np.float32)); g = torch.Generator().manual_seed(0); MAPS, NB, BM = 16, 20, 4
blocks = torch.stack([mask[int(r):int(r) + 88, 0:88] for r in np.linspace(0, 1424 - 88, NB)])
mb = blocks.repeat(MAPS, 1, 1)[:, None].to(dev); x = torch.randn(MAPS * NB, 1, 88, 88, generator=g).to(dev) * mb
y = torch.randn(MAPS * NB, 4, generator=g).to(dev); t = torch.full((MAPS * NB,), 700.0, device=dev); n = BM * NB


def bench(model, autocast=True, dtype=None, label=""):
    t_c = time.time()
    def ev(s):
        xi = torch.cat([x[s:s + n] * mb[s:s + n], mb[s:s + n]], 1); yi = y[s:s + n]
        if dtype is not None: xi, yi = xi.to(dtype), yi.to(dtype)
        return model(t[s:s + n] * 1.0 if dtype is None else t[s:s + n].to(dtype), xi, yi)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        for s in range(0, MAPS * NB, n): ev(s)
        torch.cuda.synchronize(); warm = time.time() - t_c; t0 = time.time()
        for _ in range(3): out = torch.cat([ev(s).float() for s in range(0, MAPS * NB, n)])
        torch.cuda.synchronize(); dt = (time.time() - t0) / 3 / MAPS
    return dt, out, warm


dt0, ref, _ = bench(base); print(f"{torch.cuda.get_device_name(0)}: baseline bf16 autocast {dt0 * 1e3:.1f} ms per map per evaluation", flush=True)
import torch.nn.functional as F
def gn_bf16(self, x):        # GroupNorm on bf16 activations (fp32 accumulation inside the kernel) instead of autocast's fp32 round trip
    if torch.is_autocast_enabled("cuda"):
        with torch.autocast("cuda", enabled=False):
            return F.group_norm(x.to(torch.bfloat16), self.num_groups, self.weight.to(torch.bfloat16), self.bias.to(torch.bfloat16), self.eps)
    return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
def with_gn(m):
    for mod in m.modules():
        if isinstance(mod, torch.nn.GroupNorm): mod.forward = gn_bf16.__get__(mod)
    return m
cases = [("GroupNorm in bf16, autocast", lambda: with_gn(copy.deepcopy(base)), True, None),
         ("GroupNorm in bf16 + compile (max-autotune-no-cudagraphs)", lambda: torch.compile(with_gn(copy.deepcopy(base)), mode="max-autotune-no-cudagraphs"), True, None),
         ("GroupNorm in bf16 + compile (default)", lambda: torch.compile(with_gn(copy.deepcopy(base))), True, None),
("whole network fp16", lambda: copy.deepcopy(base).half(), False, torch.float16),
         ("whole network bf16", lambda: copy.deepcopy(base).bfloat16(), False, torch.bfloat16),
         ("torch.compile (default), bf16 autocast", lambda: torch.compile(copy.deepcopy(base)), True, None),
         ("torch.compile (max-autotune-no-cudagraphs), autocast", lambda: torch.compile(copy.deepcopy(base), mode="max-autotune-no-cudagraphs"), True, None),
]
for name, make, ac, dt_ in cases:
    try:
        dt, out, warm = bench(make(), ac, dt_); err = ((out - ref).norm() / ref.norm()).item()
        print(f"  {name:>52s}: {dt * 1e3:.1f} ms (x{dt0 / dt:.2f}); first pass {warm:.0f} s; output relative diff {err:.1e}", flush=True)
    except Exception as e:
        print(f"  {name}: failed {type(e).__name__}: {str(e)[:200]}", flush=True)
