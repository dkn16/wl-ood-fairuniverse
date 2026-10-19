"""CUDA-time profile of one flow network evaluation (bf16 autocast, 4 maps = 80 blocks)."""
import sys, torch, numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "wlpkg", "pipeline"))   # needs FM_RUNS_DIR (models) and FM_DATA_DIR (mask)
import fm_common as C
from compute_latent_ps import load_run
from torch.profiler import profile, ProfilerActivity
dev = torch.device("cuda"); run, cfg, model, use_cond, ckpt = load_run("fm_cond4_xpred_v1", "raw_step60000.pt", dev, "raw"); model.eval()
print({type(m).__name__ for m in model.modules() if "Attention" in type(m).__name__})
n = 80; x = torch.randn(n, 2, 88, 88, device=dev); y = torch.randn(n, 4, device=dev); t = torch.full((n,), 700.0, device=dev)
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    for _ in range(3): model(t, x, y)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(5): model(t, x, y)
        torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=18, max_name_column_width=70))
