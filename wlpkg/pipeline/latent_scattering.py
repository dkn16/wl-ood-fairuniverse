"""
Wavelet scattering statistics of the flow latent (kymatio, order 2) as an OoD statistic.

    python latent_scattering.py --features [--field 176 --J 7]     # GPU: coefficients for held-out + test latents
    python latent_scattering.py [--field 176 --J 7]                # CPU: statistics, 10-split proxy scores

--field 88  (default, J = 5): every 88x88 latent block separately, averaged over the 17 blocks of a map.
--field 176 (J up to 7):     the latent blocks are put back at their map positions on the 1424x176 canvas (zero where
                             there is no latent) and 176x176 tiles are cut along the strip (8 tiles: rows 20 + 176 m,
                             m = 0..6, and a last tile covering block rows 13-14). Wavelets then reach 128 px, so the
                             coefficients also see correlations BETWEEN neighbouring latent blocks and the modulation
                             of small-scale latent amplitude on large scales (spatial homogeneity of the latent).

Reduced coefficients (orientation-averaged; the latent is statistically isotropic):
  s1[j]          = < |z * psi_{j,theta}| >                           averaged over theta
  s2[j1, j2, d]  = < ||z * psi_{j1,t1}| * psi_{j2,t2}| >, j2 > j1,   averaged over t1, d = |t2 - t1| folded to 0..L/2
Features: log s1 and log(s2 / s1[j1]).
"""
import argparse, os, time
import numpy as np
import fm_common as C
import combine_largescale as CL

L = 8


def feats_file(field, J):
    tag = "" if (field == 88 and J == 5) else f"_f{field}J{J}"
    return os.path.join(CL.RUN, f"scattering_features{tag}{CL.SUFFIX}.npz")


def meta_from_psi(S):
    """Coefficient layout of kymatio 0.3 Scattering2D (no .meta() in the torch frontend): order 0, then order 1 in
    filter order, then order 2 for every filter pair with j2 > j1 (outer loop over the first filter)."""
    psi = [(int(p["j"]), int(p["theta"])) for p in S.psi]
    order, j, th = [0], [(-1, -1)], [(-1, -1)]
    for (j1, t1) in psi:
        order.append(1); j.append((j1, -1)); th.append((t1, -1))
    for (j1, t1) in psi:
        for (j2, t2) in psi:
            if j2 > j1:
                order.append(2); j.append((j1, j2)); th.append((t1, t2))
    return dict(order=np.array(order), j=np.array(j), theta=np.array(th))


def reducer(meta, J):
    order, j, th = meta["order"], meta["j"], meta["theta"]
    R1 = np.zeros((len(order), J), np.float32)
    for i in np.flatnonzero(order == 1):
        R1[i, int(j[i][0])] = 1.0 / L
    pairs = [(a, b) for a in range(J) for b in range(a + 1, J)]; nd = L // 2 + 1
    R2 = np.zeros((len(order), len(pairs) * nd), np.float32); cnt = np.zeros(len(pairs) * nd)
    for i in np.flatnonzero(order == 2):
        a, b = int(j[i][0]), int(j[i][1]); d = abs(int(th[i][1]) - int(th[i][0])) % L; d = min(d, L - d)
        col = pairs.index((a, b)) * nd + d; R2[i, col] = 1.0; cnt[col] += 1
    R2 /= np.maximum(cnt, 1)
    return R1, R2, pairs, nd


def tile_rows():
    return [20 + 176 * m for m in range(7)] + [20 + 88 * 13]


def compute(zfile, S, R1, R2, field, batch_maps):
    import torch
    d = np.load(zfile); z = d["z"]; grid = d["grid"]; N, G = z.shape[:2]
    s1 = np.empty((N, R1.shape[1])); s2 = np.empty((N, R2.shape[1]))
    R1t, R2t = torch.from_numpy(R1).cuda(), torch.from_numpy(R2).cuda()
    for s in range(0, N, batch_maps):
        x = torch.from_numpy(z[s:s + batch_maps].astype(np.float32)).cuda(); n = len(x)
        if field == 88:
            x = x.reshape(-1, C.BLOCK, C.BLOCK); per = G
        else:
            canvas = torch.zeros((n, C.SHAPE[0] + 176, C.SHAPE[1]), device=x.device)
            for g, (r, c) in enumerate(grid):
                canvas[:, r:r + C.BLOCK, c:c + C.BLOCK] = x[:, g]
            rows = tile_rows(); per = len(rows)
            x = torch.stack([canvas[:, r:r + 176, :176] for r in rows], 1).reshape(-1, 176, 176)
        with torch.no_grad():
            y = torch.cat([S(x[i:i + 256]).mean(dim=(-2, -1)) for i in range(0, len(x), 256)])
        s1[s:s + n] = (y @ R1t).reshape(n, per, -1).mean(1).double().cpu().numpy()
        s2[s:s + n] = (y @ R2t).reshape(n, per, -1).mean(1).double().cpu().numpy()
    return s1, s2


def features(field, J):
    import torch
    from kymatio.scattering2d.frontend.torch_frontend import ScatteringTorch2D as Scattering2D
    t0 = time.time(); S = Scattering2D(J=J, shape=(field, field), L=L, max_order=2).cuda()
    R1, R2, pairs, nd = reducer(meta_from_psi(S), J)
    hold = os.environ.get("OOD_HOLDOUT", "latent_holdout.npz"); test = os.environ.get("OOD_TEST", "latent_test.npz")
    bm = 64 if field == 88 else 16
    h1, h2 = compute(os.path.join(CL.RUN, hold), S, R1, R2, field, bm); print(f"held-out done ({time.time() - t0:.0f}s)", flush=True)
    t1, t2 = compute(os.path.join(CL.RUN, test), S, R1, R2, field, bm)
    out = feats_file(field, J); np.savez(out, h_s1=h1, h_s2=h2, t_s1=t1, t_s2=t2, pairs=np.array(pairs), nd=nd, J=J, L=L, field=field)
    print(f"saved {out}: held-out {h1.shape} {h2.shape}, test {t1.shape} {t2.shape} ({time.time() - t0:.0f}s)")
    print("InD mean s1:", h1.mean(0).round(4))


def feature_sets(field, J):
    d = np.load(feats_file(field, J)); pairs = d["pairs"]; nd = int(d["nd"]); out = {}
    big2 = np.flatnonzero(pairs[:, 1] >= 5)                       # second-order pairs whose coarse scale is new (>= 32 px)
    for key, (s1, s2) in (("h", (d["h_s1"], d["h_s2"])), ("t", (d["t_s1"], d["t_s2"]))):
        r2 = np.log(s2.reshape(len(s2), len(pairs), nd) / s1[:, pairs[:, 0]][:, :, None]); l1 = np.log(s1)
        f = {"s1": l1, "s2ratio_iso": np.log(np.exp(r2).mean(-1)), "s2ratio": r2.reshape(len(s2), -1), "all": np.column_stack([l1, r2.reshape(len(s2), -1)])}
        if J > 5:
            f["s1 new scales (j>=5)"] = l1[:, 5:]
            f["s2ratio_iso new scales (j2>=5)"] = np.log(np.exp(r2).mean(-1))[:, big2]
            f["s2ratio_iso old scales (j2<5)"] = np.log(np.exp(r2).mean(-1))[:, np.flatnonzero(pairs[:, 1] < 5)]
        out[key] = f
    return out["h"], out["t"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--features", action="store_true"); ap.add_argument("--nseed", type=int, default=10)
    ap.add_argument("--field", type=int, default=88, choices=[88, 176]); ap.add_argument("--J", type=int, default=None)
    a = ap.parse_args(); J = a.J or (5 if a.field == 88 else 7)
    if a.features:
        return features(a.field, J)
    import ablation_stats as A
    from ps_weighting_sweep import statistic
    Fh, Ft = feature_sets(a.field, J); GRID = A.GRID
    B5h, B5t = feature_sets(88, 5) if (a.field != 88 and os.path.exists(feats_file(88, 5))) else (None, None)
    def proxy(sh, st, val):
        fl = np.array([(st > t).mean() for t in np.quantile(sh[val], 1 - GRID)]); return (fl.mean() - GRID.mean() * 0.5) / 0.5
    top2 = lambda Lm: np.sort(Lm, 1)[:, -2:].sum(1) + 1e-6 * Lm.sum(1)
    res = {}; ov = {}
    for seed in range(a.nseed):
        perm = np.random.default_rng(seed).permutation(len(Fh["s1"])); cal, val = perm[: len(perm) // 2], perm[len(perm) // 2:]
        P = A.pvalues_all(cal)
        L5h = np.column_stack([-np.log(P[k][0]) for k in A.KEYS]); L5t = np.column_stack([-np.log(P[k][1]) for k in A.KEYS])
        res.setdefault("current best: top-2 of 5", []).append(proxy(top2(L5h), top2(L5t), val))
        if B5h is not None:                                      # reference: the 88-px block scattering as 6th statistic
            sh, st = statistic("mahal", B5h["s2ratio_iso"], B5t["s2ratio_iso"], cal)
            p6 = (-np.log(np.clip(CL.smooth_pvalues(sh, sh[cal]), 1e-300, 1)), -np.log(np.clip(CL.smooth_pvalues(st, sh[cal]), 1e-300, 1)))
            res.setdefault("5 + block scattering (88 px) s2ratio_iso: top-2 of 6", []).append(proxy(top2(np.column_stack([L5h, p6[0]])), top2(np.column_stack([L5t, p6[1]])), val))
        for fs in Fh:
            sh, st = statistic("mahal", Fh[fs], Ft[fs], cal)
            res.setdefault(f"{fs} ({Fh[fs].shape[1]}), alone", []).append(proxy(sh, st, val))
            ph, pt = -np.log(np.clip(CL.smooth_pvalues(sh, sh[cal]), 1e-300, 1)), -np.log(np.clip(CL.smooth_pvalues(st, sh[cal]), 1e-300, 1))
            res.setdefault(f"   5 + {fs}: top-2 of 6", []).append(proxy(top2(np.column_stack([L5h, ph])), top2(np.column_stack([L5t, pt])), val))
            res.setdefault(f"   5 + {fs}: Fisher of 6", []).append(proxy(L5h.sum(1) + ph, L5t.sum(1) + pt, val))
            if seed == 0:
                b = top2(L5t) > np.quantile(top2(L5h)[val], 0.99); q = st > np.quantile(sh[val], 0.99); ov[fs] = (q.mean(), np.mean(~b & q))
    base = np.array(res["current best: top-2 of 5"])
    print(f"scattering on {a.field}x{a.field} fields, J = {J}; predicted score (leaderboard-calibrated proxy), {a.nseed} splits; d = paired difference vs the current best\n")
    for n, r in res.items():
        r = np.array(r); d = r - base
        print(f"{n:>58s}  {r.mean():.3f} +- {r.std():.3f}   d {d.mean():+.3f} +- {d.std():.3f}")
    print("\nflagged at FPR 1% (split 0): " + "; ".join(f"{k}: {v[0]:.3f}, new {v[1]:.3f}" for k, v in ov.items()))


if __name__ == "__main__":
    main()
