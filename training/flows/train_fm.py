"""
Train a flow-matching model on 88x88 blocks of Phase-2 convergence maps (DDP via torchrun).

    torchrun --standalone --nproc_per_node=4 train_fm.py --cond none  --name fm_uncond_v1
    torchrun --standalone --nproc_per_node=4 train_fm.py --cond cosmo --name fm_cond_v1

Loss: masked MSE between the predicted velocity and x1 - x0 (v-prediction, no 1/(1-t)
weighting). EMA weights are what gets evaluated and saved as the model. Checkpoints every
--ckpt_every steps with automatic resume from <run>/last_checkpoint.pt (preempt queue).
"""

import argparse
import copy
import json
import os
import subprocess
import sys
import time

import matplotlib
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import fm_common as C
from fm_data import TrainBlocks, ValBlocks


def setup_distributed():
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return dist.get_rank(), dist.get_world_size(), local_rank
    return 0, 1, 0


def claim_run(out):
    """Run-level lock: several Slurm submissions may exist for one run (queue hedging,
    continuations). If another job is currently RUNNING this run, exit; otherwise record
    this job as the owner. Read at run time, so it protects every pending submission."""
    me = os.environ.get("SLURM_JOB_ID")
    if not me:
        return
    lock = os.path.join(out, "owner_job")
    if os.path.exists(lock):
        owner = open(lock).read().strip()
        if owner and owner != me:
            st = subprocess.run(["squeue", "-h", "-j", owner, "-o", "%T"],
                                capture_output=True, text=True).stdout.strip()
            if st in ("RUNNING", "COMPLETING"):
                print(f"run {out} is being trained by job {owner}; job {me} exits", flush=True)
                sys.exit(0)
    if os.environ.get("RANK", "0") == "0":
        os.makedirs(out, exist_ok=True)
        with open(lock, "w") as f:
            f.write(me)


def masked_mse(v, u, mask):
    per = ((v - u) ** 2 * mask).sum(dim=(1, 2, 3)) / mask.sum(dim=(1, 2, 3)).clamp(min=1.0)
    return per.mean()


@torch.no_grad()
def evaluate(model, val_dl, device, use_cond, train_clip, n_latent_blocks=64):
    """Deterministic v-space val loss at fixed uniform (t, x0) per block (same clip as
    training, so v- and x-parametrizations are comparable), plus latent whiteness."""
    model.eval()
    tot, n = 0.0, 0
    zz = []
    for bi, (x1, mask, y) in enumerate(val_dl):
        x1, mask, y = x1.to(device), mask.to(device), (y.to(device) if use_cond else None)
        g = torch.Generator(device=device).manual_seed(1000 + bi)
        x0 = torch.randn(x1.shape, device=device, generator=g) * mask
        t = torch.rand(x1.shape[0], device=device, generator=g)
        xt = (1 - t.view(-1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1) * x1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = C.velocity(model, xt, mask, t, y, clip=train_clip)
        tot += masked_mse(v.float(), (x1 - x0), mask).item() * x1.shape[0]
        n += x1.shape[0]
        if sum(z.shape[0] for z in zz) < n_latent_blocks:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = C.latent(model, x1, mask, y, steps=50, method="midpoint", generator=g).float()
            zz.append(((z * mask) ** 2).sum(dim=(1, 2, 3)) / mask.sum(dim=(1, 2, 3)))
    zz = torch.cat(zz)[:n_latent_blocks]
    model.train()
    return tot / n, zz.mean().item(), zz.std().item()


@torch.no_grad()
def sample_grid(model, val_ds, device, use_cond, path, n=8):
    """Data blocks (top) vs samples with the same mask/condition (bottom)."""
    model.eval()
    xs, ms, ys = zip(*[val_ds[i * 17 + (i % 17)] for i in range(n)])
    x1, mask, y = torch.stack(xs).to(device), torch.stack(ms).to(device), torch.stack(ys).to(device)
    g = torch.Generator(device=device).manual_seed(7)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        xs_gen = C.sample(model, mask, y if use_cond else None, steps=100, generator=g).float()
    fig, ax = plt.subplots(2, n, figsize=(2.2 * n, 4.8))
    for i in range(n):
        for row, img in enumerate([x1[i, 0], xs_gen[i, 0]]):
            ax[row, i].imshow(img.cpu().numpy(), vmin=-2.5, vmax=3.5, cmap="viridis")
            ax[row, i].set_xticks([]); ax[row, i].set_yticks([])
        ax[0, i].set_title(f"Om={y[i,0]:+.2f} S8={y[i,1]:+.2f} (std)", fontsize=7)
    ax[0, 0].set_ylabel("data"); ax[1, 0].set_ylabel("sample")
    plt.tight_layout(); plt.savefig(path, dpi=80); plt.close(fig)
    model.train()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cond", choices=["none", "cosmo", "cosmo_nuis"], required=True,
                   help="cosmo: (Om, S8); cosmo_nuis: (Om, S8, T_AGN, f0)")
    p.add_argument("--name", required=True, help="run name (dir under fm_runs)")
    p.add_argument("--param", choices=["v", "x"], default="v",
                   help="v: predict velocity (CFM); x: predict x1, v-space loss (JiT recipe)")
    p.add_argument("--t_dist", choices=["uniform", "logit_normal"], default=None,
                   help="default: uniform for --param v, logit_normal(-0.8, 0.8) for --param x")
    p.add_argument("--n_holdout", type=int, default=20,
                   help="held-out realizations (x101 cosmologies), nested in the CNN's held-out set")
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--batch_size", type=int, default=64, help="per GPU")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--ema", type=float, default=0.9995)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--ckpt_every", type=int, default=5000)
    p.add_argument("--resume_every", type=int, default=1000,
                   help="also refresh last_checkpoint.pt (no eval) every N steps, to survive timeouts")
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--n_val_maps", type=int, default=48)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise_sigma", type=float, default=None,
                   help="shape-noise level added in training (default NOISE_SIGMA); 0 = train on the noiseless signal, the observed map is then the\n"
                        "interpolant at t = 1 / (1 + NOISE_SIGMA / MAP_STD) = 0.522 (compute_latent_ps.py --xt_from_obs --t_start 0.522)")
    p.add_argument("--init", default=None,
                   help="initial weights for a new run (a raw_step*.pt / ema_step*.pt state dict), e.g. to fine-tune on a larger "
                        "tile (FM_TILE); ignored when the run already has a last_checkpoint.pt")
    args = p.parse_args()
    if args.noise_sigma is not None:
        import fm_data as _fd; _fd.NOISE = args.noise_sigma
    use_cond = args.cond != "none"
    cond_cols = C.COND_COLS[args.cond] or [0, 1]      # unconditional: labels carried but unused
    if args.t_dist is None:
        args.t_dist = "uniform" if args.param == "v" else "logit_normal"
    train_clip = C.X_CLIP_TRAIN if args.param == "x" else C.X_CLIP_INFER
    claim_run(os.path.join(C.RUNS_DIR, args.name))

    rank, world, local_rank = setup_distributed()
    is_main = rank == 0
    device = torch.device(f"cuda:{local_rank}")
    torch.manual_seed(args.seed + rank)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    def log(*a):
        if is_main:
            print(*a, flush=True)

    out = os.path.join(C.RUNS_DIR, args.name)
    os.makedirs(out, exist_ok=True)

    # ---------------- data
    t0 = time.time()
    mask = C.load_mask()
    kappa = C.load_kappa_full(mask)
    labels = C.load_labels()[:, :, cond_cols].astype(np.float32)
    train_idx, val_idx = C.flow_split(args.n_holdout)
    k_train = kappa[:, train_idx].reshape(-1, *C.SHAPE)
    k_val = kappa[:, val_idx].reshape(-1, *C.SHAPE)
    del kappa
    y_train = labels[:, train_idx].reshape(-1, len(cond_cols))
    y_val = labels[:, val_idx].reshape(-1, len(cond_cols))
    y_mean, y_std = y_train.mean(0), y_train.std(0)
    ys_train, ys_val = (y_train - y_mean) / y_std, (y_val - y_mean) / y_std
    log(f"data: train maps {len(k_train)}, val maps {len(k_val)}, loaded in {time.time()-t0:.0f}s")

    steps_per_epoch = 1000
    train_ds = TrainBlocks(k_train, ys_train, mask, length=steps_per_epoch * args.batch_size)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.workers, pin_memory=True, persistent_workers=True,
                          drop_last=True)
    if is_main:
        # fixed val maps: spread over cosmologies (every k-th map of the val split)
        val_maps = np.linspace(0, len(k_val) - 1, args.n_val_maps).astype(int)
        val_ds = ValBlocks(k_val, ys_val, mask, val_maps)
        val_dl = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4)
        log(f"val blocks: {len(val_ds)} (fixed grid on {len(val_maps)} held-out maps); "
            f"train crop positions: {len(train_ds.pos)}")

    # ---------------- model
    net = C.build_model(use_cond, width=args.width, param=args.param, cond_dim=len(cond_cols)).to(device)
    if args.init and not os.path.exists(os.path.join(C.RUNS_DIR, args.name, "last_checkpoint.pt")):
        sd = torch.load(args.init, map_location="cpu")
        net.load_state_dict(sd["model"] if "model" in sd else sd)
        log(f"initialised from {args.init}")
    n_par = sum(q.numel() for q in net.parameters())
    log(f"model: cond={args.cond}, param={args.param}, t_dist={args.t_dist}, {n_par/1e6:.1f}M params")
    ema_net = copy.deepcopy(net).eval()
    for q in ema_net.parameters():
        q.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0, betas=(0.9, 0.99))

    def lr_lambda(step):
        if step < args.warmup:
            return (step + 1) / args.warmup
        prog = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
        return 0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    start_step, history = 0, []
    ckpt_path = os.path.join(out, "last_checkpoint.pt")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"]); ema_net.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_step, history = ck["step"], ck["history"]
        log(f"resumed from step {start_step}")
    if is_main:
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump({**vars(args), "label_mean": y_mean.tolist(), "label_std": y_std.tolist(),
                       "map_std": C.MAP_STD, "noise_sigma": C.NOISE_SIGMA, "t_scale": C.T_SCALE,
                       "x_clip_train": C.X_CLIP_TRAIN, "x_clip_infer": C.X_CLIP_INFER, "train_noise_sigma": (args.noise_sigma if args.noise_sigma is not None else C.NOISE_SIGMA),
                       "in_ch": 2, "block": C.BLOCK, "tile": [C.BLOCK_H, C.BLOCK_W], "split_seed": C.SPLIT_SEED,
                       "holdout_realizations": val_idx.tolist()}, f, indent=1)
    model = DDP(net, device_ids=[local_rank]) if world > 1 else net

    # ---------------- train
    step, run_loss, nb, t_log = start_step, 0.0, 0, time.time()
    model.train()
    while step < args.steps:
        for x1, mask_b, y in train_dl:
            if step >= args.steps:
                break
            x1 = x1.to(device, non_blocking=True)
            mask_b = mask_b.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True) if use_cond else None
            x0 = torch.randn_like(x1) * mask_b
            t = C.sample_t(x1.shape[0], device, args.t_dist)
            tt = t.view(-1, 1, 1, 1)
            xt = (1 - tt) * x0 + tt * x1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = C.velocity(model, xt, mask_b, t, y, clip=train_clip)
            loss = masked_mse(v.float(), x1 - x0, mask_b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, pn in zip(ema_net.parameters(), net.parameters()):
                    pe.mul_(args.ema).add_(pn.detach(), alpha=1 - args.ema)
            step += 1
            run_loss += loss.item(); nb += 1

            if step % args.log_every == 0:
                dt = time.time() - t_log
                log(f"step {step:6d} | loss {run_loss/nb:.4f} | lr {sched.get_last_lr()[0]:.2e} | "
                    f"{args.log_every/dt:.2f} it/s | eta {(args.steps-step)/(args.log_every/dt)/3600:.1f} h")
                run_loss, nb, t_log = 0.0, 0, time.time()

            if is_main and step % args.resume_every == 0 and step % args.ckpt_every != 0:
                torch.save({"model": net.state_dict(), "ema": ema_net.state_dict(),
                            "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "step": step, "history": history}, ckpt_path + ".tmp")
                os.replace(ckpt_path + ".tmp", ckpt_path)

            if step % args.ckpt_every == 0 or step == args.steps:
                if is_main:
                    tv = time.time()
                    val_loss, z2, z2s = evaluate(ema_net, val_dl, device, use_cond, train_clip)
                    sample_grid(ema_net, val_ds, device, use_cond, os.path.join(out, f"samples_step{step}.png"))
                    history.append({"step": step, "val_loss_ema": val_loss, "latent_z2_mean": z2,
                                    "latent_z2_std": z2s, "lr": sched.get_last_lr()[0]})
                    print(f"  [ckpt {step}] val loss (EMA) {val_loss:.4f} | latent ||z||^2/n = {z2:.3f} +- {z2s:.3f} "
                          f"(white=1) | eval {time.time()-tv:.0f}s", flush=True)
                    torch.save(ema_net.state_dict(), os.path.join(out, f"ema_step{step}.pt"))
                    torch.save(net.state_dict(), os.path.join(out, f"raw_step{step}.pt"))   # non-EMA snapshot
                    torch.save({"model": net.state_dict(), "ema": ema_net.state_dict(),
                                "opt": opt.state_dict(), "sched": sched.state_dict(),
                                "step": step, "history": history}, ckpt_path + ".tmp")
                    os.replace(ckpt_path + ".tmp", ckpt_path)
                    with open(os.path.join(out, "history.json"), "w") as f:
                        json.dump(history, f, indent=1)
                if world > 1:
                    dist.barrier()
                t_log = time.time()

    log("done")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
