"""
Latents (data -> noise, midpoint-100) and latent power spectra for a trained flow model.

    torchrun --standalone --nproc_per_node=4 compute_latent_ps.py --name fm_uncond_vpred_v1 \
        --weights raw --split test
    torchrun --standalone --nproc_per_node=4 compute_latent_ps.py --name fm_cond_vpred_v1 \
        --split test --cond_file <npy with (10000, 2) Om,S8 predictions>

For every map the 17 fixed 88x88 blocks are cut (same grid as the old pipeline), the
latent z is computed, and per block we store the radially binned power spectrum of z
(63 bins), ||z||^2 / n_valid, and the latent itself (float16). Held-out maps get shape
noise with a fixed per-map seed; public test maps are already noisy.

Resumable: every --save_every maps each rank writes a part file under
<run>/_parts_<split><tag>/. On (re)start, maps already present in any part file are
skipped, so a preempted and requeued job continues where it stopped. Every random
number is seeded per map, so a resumed run gives exactly the same result.

Output: <run>/latent_<split>[<tag>].npz with
    ps (N, 17, 63), z2 (N, 17), z (N, 17, 88, 88) float16, cond (N, 2) or empty,
    map_ids, ps_white (17, 63) = PS of mask * N(0, 1) for each block (reference).
"""

import argparse
import datetime
import glob
import json
import os
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist

import fm_common as C


def load_run(name, ckpt, device, weights="ema"):
    """weights='ema': EMA weights from ema_step<N>.pt (ckpt='latest' = highest step).
    weights='raw': non-EMA weights; ckpt='latest' reads last_checkpoint.pt (most recent
    step only), otherwise a pinned copy such as raw_step25000.pt."""
    run = os.path.join(C.RUNS_DIR, name)
    cfg = json.load(open(os.path.join(run, "config.json")))
    use_cond = cfg["cond"] != "none"
    tile = cfg.get("tile", [88, 88])
    assert tile == [C.BLOCK_H, C.BLOCK_W], f"{name} was trained on {tile[0]}x{tile[1]} tiles; run with FM_TILE={tile[0]}x{tile[1]}"
    model = C.build_model(use_cond, width=cfg["width"], param=cfg.get("param", "v"),
                          cond_dim=len(cfg["label_mean"])).to(device)
    if weights == "raw":
        if ckpt == "latest":
            ck = torch.load(os.path.join(run, "last_checkpoint.pt"), map_location=device)
            model.load_state_dict(ck["model"])
            ckpt = f"last_checkpoint.pt[model]@step{ck['step']}"
        else:
            sd = torch.load(os.path.join(run, ckpt), map_location=device)
            model.load_state_dict(sd["model"] if "model" in sd else sd)
    else:
        if ckpt == "latest":                 # sort by step number, not lexicographically
            ckpt = max((f for f in os.listdir(run) if f.startswith("ema_step")),
                       key=lambda f: int(f[len("ema_step"):-len(".pt")]))
        model.load_state_dict(torch.load(os.path.join(run, ckpt), map_location=device))
    model.eval()
    return run, cfg, model, use_cond, ckpt


def split_source(split, mask, cfg, cond_file, limit=0, n_real=0, maps_file=None, noise_seed_base=None):
    """Lazy access to the maps of a split: returns (get_map, N, needs_noise, cond, ids),
    where get_map(n) gives the float32 (H, W) map, zero outside the mask. Nothing is
    materialized up front, so each rank only reads the maps it processes."""
    if split == "holdout":
        flat = np.load(os.path.join(C.DATA_DIR, C.KAPPA_FILE), mmap_mode="r")
        labels = C.load_labels()[:, :, C.COND_COLS.get(cfg["cond"]) or [0, 1]].astype(np.float32)
        hold_all = np.array(cfg["holdout_realizations"])
        ids_all = np.array([(c, r) for c in range(C.NCOSMO) for r in hold_all])   # full hold-out order
        hold = hold_all[:n_real] if n_real else hold_all   # first n_real realizations of EVERY cosmology
        ids = np.array([(c, r) for c in range(C.NCOSMO) for r in hold])
        if limit:
            ids = ids[:limit]
        if cond_file:                        # e.g. BNN-predicted (Om, S8), one row per map in ids_all order
            cond_all = np.load(cond_file).astype(np.float32)
            assert len(cond_all) == len(ids_all), f"{cond_file}: {len(cond_all)} rows, expected {len(ids_all)}"
            row = {tuple(k): i for i, k in enumerate(ids_all)}
            cond = cond_all[[row[tuple(k)] for k in ids]]
        else:                                # true labels
            cond = labels[ids[:, 0], ids[:, 1]]

        def get_map(n):
            m = np.zeros(C.SHAPE, np.float32)
            m[mask] = flat[ids[n, 0], ids[n, 1]]
            return m
        # position of every selected map in the FULL hold-out order: the random seeds (shape noise, start noise, probes) use it,
        # so a subset (--n_real) gets exactly the noisy maps of the full run - the maps the conditioning predictions were made on
        full = {tuple(k): i for i, k in enumerate(ids_all)}
        get_map.seed_index = np.array([full[tuple(k)] for k in ids])
        return get_map, len(ids), True, cond, ids
    if split in ("test", "file"):
        # test: the public test file; file: any (N, n_observed) array of flat maps (the packaged pipeline), with
        # noise_seed_base set when the maps are noiseless (held-out simulations): noise seed = base + map index
        flat = np.load(os.path.join(C.DATA_DIR, C.TEST_FILE) if split == "test" else maps_file, mmap_mode="r")
        assert flat.ndim == 2 and flat.shape[1] == int(mask.sum()), f"flat maps {flat.shape} do not match the mask ({int(mask.sum())} observed pixels)"
        n = limit or len(flat)
        cond = np.load(cond_file).astype(np.float32)[:n] if cond_file else None

        def get_map(i):
            m = np.zeros(C.SHAPE, np.float32)
            m[mask] = flat[i]
            return m
        if noise_seed_base is not None:
            get_map.seed_index = np.arange(n) + noise_seed_base - 2_000_000     # noise seed 2_000_000 + seed_index, as for the hold-out split
        return get_map, n, noise_seed_base is not None, cond, np.arange(n)
    raise ValueError(split)


def atomic_savez(path, **arrays):
    tmp = os.path.join(os.path.dirname(path), "tmp_" + os.path.basename(path))
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def already_finished(out, N, ckpt, weights, steps, method, t_start, logdet=0):
    """True if <out> is a complete result for exactly these settings. Slurm can requeue a
    preempt job that had in fact finished (preemption landing during teardown); the merge
    deletes the part files, so without this check the requeue recomputes everything."""
    if not os.path.exists(out):
        return False
    try:
        d = np.load(out)
        if logdet and ("logdet" not in d.files or d["logdet"].shape[-1] != logdet):
            return False                     # the Jacobian term was requested but is not in the existing file
        return (len(d["map_ids"]) == N and d["z2"].shape[0] == N
                and str(d["ckpt"]) == ckpt and str(d["weights"]) == weights
                and int(d["steps"]) == steps and str(d["method"]) == method
                and float(d["t_start"]) == (t_start if t_start is not None else -1.0))
    except Exception:
        return False


DEFAULT_LOGDET = 2       # Hutchinson probes for the Jacobian term saved by default (see --logdet)


def has_legacy_parts(parts_dir):
    """True if the directory holds part files written without the Jacobian term."""
    for f in glob.glob(os.path.join(parts_dir, "part_*.npz")):
        try:
            if "logdet" not in np.load(f).files:
                return True
        except Exception:
            pass
    return False


def done_indices(parts_dir, need_logdet=False):
    done = set()
    for f in glob.glob(os.path.join(parts_dir, "part_*.npz")):
        try:
            q = np.load(f)
            if need_logdet and "logdet" not in q.files:      # written without the Jacobian term: recompute these maps
                continue
            done.update(q["idx"].tolist())
        except Exception as e:               # a file cut off mid-write is ignored and recomputed
            print(f"  ignoring unreadable part {f}: {e}", flush=True)
    return done


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--ckpt", default="latest")
    p.add_argument("--split", choices=["holdout", "test", "file"], required=True)
    p.add_argument("--maps", default=None, help="--split file: .npy of flat maps (N, n_observed), as the public test file")
    p.add_argument("--noise_seed_base", type=int, default=None,
                   help="--split file: add shape noise (NOISE_SIGMA) with numpy seed base + map index (noiseless simulations)")
    p.add_argument("--out", default=None, help="output .npz (default <run>/latent_<split><tag>.npz); part files go next to it")
    p.add_argument("--xt_from_obs", action="store_true",
                   help="clean-signal flow: the observed map IS the interpolant at t_start (x_t = t_start * x, no start noise added)")
    p.add_argument("--cond_file", default=None,
                   help="(N,2) raw Om,S8 per map, e.g. BNN predictions: required for a conditional model on the "
                        "test split; on the holdout split it replaces the true labels (rows in full hold-out order)")
    p.add_argument("--tag", default="", help="suffix for the output file")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--method", default="midpoint")   # midpoint, euler, ab2, ab2_<grid>, dpm2[_<grid>] (fm_common.integrate)
    p.add_argument("--t_start", type=float, default=None,
                   help="start time of the reverse ODE (default 0.95 for x-models, 1.0 for v-models)")
    p.add_argument("--clip", type=float, default=None,
                   help="inference clip of (1 - t) in the x -> v division (default 1e-3). Training uses 0.05, so a start "
                        "above t = 0.95 REQUIRES --clip 0.05 (otherwise the velocity is inflated by 0.05 / (1 - t)); "
                        "only meaningful for a model trained with enough samples at t > 0.95 (uniform t)")
    p.add_argument("--batch_maps", type=int, default=4, help="maps per batch (x17 blocks)")
    p.add_argument("--save_every", type=int, default=100, help="maps per rank between part files")
    p.add_argument("--limit", type=int, default=0, help="only the first N maps (testing; covers few cosmologies)")
    p.add_argument("--n_real", type=int, default=0,
                   help="holdout only: use the first K held-out realizations of all 101 cosmologies (101*K maps)")
    p.add_argument("--weights", choices=["ema", "raw"], default="ema",
                   help="ema: EMA weights; raw: non-EMA weights")
    p.add_argument("--force", action="store_true",
                   help="recompute even if the output already exists for the same settings "
                        "(needed after retraining a run to the same step)")
    p.add_argument("--logdet", type=int, default=None,
                   help="K > 0: also save the Jacobian term int div v dt per block, estimated with K Hutchinson probes "
                        "(fixed per map, seed 4_000_000 + n); needs gradients: ~2-3x the cost, midpoint only, <= 2 maps per "
                        f"batch. 0: off. Default: {DEFAULT_LOGDET}, except that an output started or completed without the "
                        "term is continued / kept without it (pass K explicitly to add it).")
    p.add_argument("--logdet_fp32", action="store_true", help="run the Jacobian pass in float32 instead of bfloat16")
    p.add_argument("--blocks", default=None,
                   help="'r,c;r,c;...' block origins instead of the fixed 17-block grid, e.g. the 3 blocks that cover the "
                        "observed pixels the grid misses: '812,88;900,88;1336,0' (needs a --tag)")
    p.add_argument("--eps_seed", type=int, default=3_000_000,
                   help="seed base of the per-map start noise eps (default 3_000_000; another value = an independent draw)")
    args = p.parse_args()
    assert args.blocks is None or args.tag, "--blocks needs a --tag so the output is not confused with the grid latents"

    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl", timeout=datetime.timedelta(hours=3))
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run, cfg, model, use_cond, ckpt = load_run(args.name, args.ckpt, device, args.weights)
    if os.environ.get("FM_GN_BF16", "0") == "1":      # opt-in GroupNorm on bf16 activations (fm_common.groupnorm_bf16; 1.25x)
        C.groupnorm_bf16(model)
        if rank == 0: print("GroupNorm on bf16 activations (FM_GN_BF16=1)", flush=True)
    if os.environ.get("FM_COMPILE", "0") == "1":      # opt-in torch.compile of the UNet (speed only; numerics equal within bf16 noise)
        model = torch.compile(model, mode=os.environ.get("FM_COMPILE_MODE", "default"))
    if cfg.get("param", "v") == "x" and args.t_start is not None and args.t_start > 1 - C.X_CLIP_TRAIN + 1e-9:
        assert args.clip is not None and abs(args.clip - C.X_CLIP_TRAIN) < 1e-9, \
            f"t_start {args.t_start} > {1 - C.X_CLIP_TRAIN}: pass --clip {C.X_CLIP_TRAIN} (the training clip)"
    if args.clip is not None:                # same clip in every velocity evaluation of this process
        _velocity = C.velocity
        C.velocity = lambda model, x, mask, t, y=None, clip=args.clip: _velocity(model, x, mask, t, y, clip=args.clip)
        if rank == 0:
            print(f"inference clip of (1 - t): {args.clip}", flush=True)
    mask = C.load_mask()
    get_map, N, needs_noise, cond, ids = split_source(args.split, mask, cfg, args.cond_file,
                                                      args.limit, args.n_real, args.maps, args.noise_seed_base)
    if use_cond:
        assert cond is not None, "conditional model needs --cond_file on the test split"
        if rank == 0:
            print(f"conditioning: {'file ' + args.cond_file if args.cond_file else 'true labels'}", flush=True)
        cond_std = (cond - np.array(cfg["label_mean"])) / np.array(cfg["label_std"])

    out = args.out or os.path.join(run, f"latent_{args.split}{args.tag}.npz")
    parts_dir = os.path.join(run, f"_parts_{args.split}{args.tag}") if args.out is None else os.path.join(os.path.dirname(out), "_parts_" + os.path.basename(out)[:-4])
    grid = C.fixed_block_grid() if args.blocks is None else [tuple(int(v) for v in b.split(",")) for b in args.blocks.split(";")]
    if rank == 0:
        print(f"{len(grid)} blocks" + (f" (custom: {grid})" if args.blocks else f" (FM_BLOCKS={C.NBLOCKS})") + "; observed fraction "
              + ", ".join(f"{mask[r:r + C.BLOCK_H, c:c + C.BLOCK_W].mean():.2f}" for r, c in grid), flush=True)
    # never continue or overwrite an output / part files computed with another block layout (e.g. the 17-block files of
    # September under the 20-block default): that needs another --tag, or --force to replace the output
    for f in [out] + glob.glob(os.path.join(parts_dir, "part_*.npz")):
        if not os.path.exists(f):
            continue
        try:
            g = np.load(f)["grid"] if f == out else np.load(f)["z"].shape[1]
        except Exception:
            continue
        if f == out and (np.array_equal(g, np.array(grid)) or args.force):
            continue
        if f != out and int(g) == len(grid):
            continue
        raise RuntimeError(f"{f} was computed with another block layout ({g.tolist() if f == out else int(g)} vs {len(grid)} blocks now): "
                           f"use another --tag (or --force to replace the output, after deleting {parts_dir}; FM_BLOCKS=17 reproduces the old layout)")
    if args.logdet is None:                  # default: save the Jacobian term, but never change the mode of an existing output
        args.logdet = DEFAULT_LOGDET if args.method == "midpoint" else 0
        if args.logdet and not args.force:
            legacy_out = already_finished(out, N, ckpt, args.weights, args.steps, args.method, args.t_start, 0) \
                and "logdet" not in np.load(out).files
            if legacy_out or has_legacy_parts(parts_dir):
                args.logdet = 0
                if rank == 0:
                    print("note: this output was started/completed without the Jacobian term and is continued/kept that way; "
                          "pass --logdet K (and a new --tag, or --force) to compute it", flush=True)
    if args.logdet:
        assert args.method == "midpoint", "--logdet is implemented for the midpoint integrator"
        args.batch_maps = min(args.batch_maps, 2)
        for q in model.parameters():         # gradients are needed with respect to the input only
            q.requires_grad_(False)
    if not args.force and already_finished(out, N, ckpt, args.weights, args.steps, args.method, args.t_start, args.logdet):
        if rank == 0:
            print(f"{out} is already complete for these settings; nothing to do (--force to recompute)",
                  flush=True)
        if world > 1:
            dist.destroy_process_group()
        return

    os.makedirs(parts_dir, exist_ok=True)
    done = done_indices(parts_dir, need_logdet=bool(args.logdet))
    my = np.array([n for n in range(rank, N, world) if n not in done], dtype=np.int64)
    if rank == 0:
        print(f"{args.name}/{ckpt}: {args.split} split, {N} maps ({len(done)} already done), "
              f"{args.method}-{args.steps}, {world} rank(s)", flush=True)

    G = len(grid)
    mask_blocks = torch.from_numpy(np.stack(
        [mask[r:r + C.BLOCK_H, c:c + C.BLOCK_W] for r, c in grid]).astype(np.float32))[:, None].to(device)

    # reference: PS of masked white noise for each block (average over draws)
    g = torch.Generator(device=device).manual_seed(0)
    acc = 0
    for _ in range(64):
        w = torch.randn((G, 1, C.BLOCK_H, C.BLOCK_W), device=device, generator=g) * mask_blocks
        acc = acc + C.radial_power_spectrum(w)[1]
    ps_white = (acc / 64).cpu().numpy()

    seed_index = getattr(get_map, "seed_index", None)
    buf = {"idx": [], "ps": [], "z2": [], "z": []}
    if args.logdet:
        buf["logdet"] = []
        buf["path"] = []

    def flush():
        if not buf["idx"]:
            return
        idx = np.concatenate(buf["idx"])
        extra = {"logdet": np.concatenate(buf["logdet"]), "path_stats": np.concatenate(buf["path"])} if args.logdet else {}
        atomic_savez(os.path.join(parts_dir, f"part_r{rank}_{idx[0]:06d}.npz"), idx=idx,
                     ps=np.concatenate(buf["ps"]), z2=np.concatenate(buf["z2"]), z=np.concatenate(buf["z"]), **extra)
        for v in buf.values():
            v.clear()

    t0, n_done = time.time(), 0
    for bi in range(0, len(my), args.batch_maps):
        sel = my[bi:bi + args.batch_maps]
        blocks, eps, probes = [], [], []
        for n in sel:
            m = get_map(int(n))
            sn = int(seed_index[n]) if seed_index is not None else int(n)
            if needs_noise:
                rng = np.random.default_rng(2_000_000 + sn)
                m = m + C.NOISE_SIGMA * rng.standard_normal(C.SHAPE, dtype=np.float32) * mask
            m = m / C.MAP_STD
            blocks.append(np.stack([m[r:r + C.BLOCK_H, c:c + C.BLOCK_W] for r, c in grid]))
            gen = torch.Generator(device=device).manual_seed(args.eps_seed + sn)
            eps.append(torch.randn((G, 1, C.BLOCK_H, C.BLOCK_W), device=device, generator=gen))
            if args.logdet:                  # Rademacher probes, fixed per map
                gp = torch.Generator(device=device).manual_seed(4_000_000 + sn)
                probes.append(torch.randint(0, 2, (G, args.logdet, 1, C.BLOCK_H, C.BLOCK_W), device=device, generator=gp).float() * 2 - 1)
        x1 = torch.from_numpy(np.stack(blocks).astype(np.float32)).view(-1, 1, C.BLOCK_H, C.BLOCK_W).to(device)
        mb = mask_blocks.repeat(len(sel), 1, 1, 1)
        y = None
        if use_cond:
            y = torch.from_numpy(cond_std[sel].astype(np.float32)).to(device).repeat_interleave(G, dim=0)
        if args.logdet:
            z, ld, pth = C.latent_with_logdet(model, x1, mb, y, steps=args.steps, t_start=args.t_start, eps=torch.cat(eps),
                                              probes=torch.cat(probes) * mb[:, None], amp=not args.logdet_fp32)
            buf["logdet"].append(ld.view(len(sel), G, -1).float().cpu().numpy())
            buf["path"].append(pth.view(len(sel), G, C.PATH_BINS, 6).cpu().numpy())
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if args.xt_from_obs:             # x_t = t0 * x_obs: the observation's own noise plays the interpolant noise
                    z = C.integrate(model, args.t_start * x1 * mb, mb, y, args.t_start, 0.0, args.steps, args.method).float()
                else:
                    z = C.latent(model, x1, mb, y, steps=args.steps, method=args.method,
                                 t_start=args.t_start, eps=torch.cat(eps)).float()
        z = z * mb
        _, ps = C.radial_power_spectrum(z)
        z2 = (z ** 2).sum(dim=(1, 2, 3)) / mb.sum(dim=(1, 2, 3))
        buf["idx"].append(sel)
        buf["ps"].append(ps.view(len(sel), G, -1).cpu().numpy())
        buf["z2"].append(z2.view(len(sel), G).cpu().numpy())
        buf["z"].append(z.view(len(sel), G, C.BLOCK_H, C.BLOCK_W).half().cpu().numpy())
        n_done += len(sel)
        if sum(len(i) for i in buf["idx"]) >= args.save_every:
            flush()
        if rank == 0 and (bi // args.batch_maps) % 25 == 0:
            el = time.time() - t0
            print(f"  rank 0: {n_done}/{len(my)} maps, {el / max(n_done, 1):.2f} s/map, "
                  f"eta {el / max(n_done, 1) * (len(my) - n_done) / 3600:.1f} h", flush=True)
    flush()

    if world > 1:
        dist.barrier()
    if rank == 0:
        files = sorted(glob.glob(os.path.join(parts_dir, "part_*.npz")))
        parts = [np.load(f) for f in files]
        if args.logdet:
            parts = [q for q in parts if "logdet" in q.files]
        idx = np.concatenate([q["idx"] for q in parts])
        uniq, first = np.unique(idx, return_index=True)
        missing = np.setdiff1d(np.arange(N), uniq)
        if len(missing):
            raise RuntimeError(f"{len(missing)} maps missing after all ranks finished, e.g. {missing[:10]}; "
                               f"rerun the same command to fill them in")
        order = first[np.argsort(uniq)]      # position of each map 0..N-1 in the concatenation
        extra = {}
        if args.logdet:                      # Jacobian term per block and probe, and the pixel count needed to form log p
            extra = {"logdet": np.concatenate([q["logdet"] for q in parts])[order], "path_stats": np.concatenate([q["path_stats"] for q in parts])[order],
                     "npix": mask_blocks.sum(dim=(1, 2, 3)).cpu().numpy(),
                     "logdet_fp32": args.logdet_fp32}
        atomic_savez(out, **extra,
                     ps=np.concatenate([q["ps"] for q in parts])[order],
                     z2=np.concatenate([q["z2"] for q in parts])[order],
                     z=np.concatenate([q["z"] for q in parts])[order],
                     cond=cond if cond is not None else np.zeros((0, 2), np.float32),
                     map_ids=ids, ps_white=ps_white, grid=np.array(grid),
                     ckpt=ckpt, weights=args.weights, steps=args.steps, method=args.method,
                     t_start=(args.t_start if args.t_start is not None else -1.0),
                     clip=(args.clip if args.clip is not None else -1.0), eps_seed=args.eps_seed, xt_from_obs=args.xt_from_obs)
        del parts
        shutil.rmtree(parts_dir)
        d = np.load(out)
        print(f"saved {out}: ps {d['ps'].shape}, z {d['z'].shape}; mean ||z||^2/n = {d['z2'].mean():.3f} "
              f"(white = 1); this run {time.time() - t0:.0f}s", flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
