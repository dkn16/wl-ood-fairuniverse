"""Paired noise repeats from saved warm starts and every retained pSMILE weight set."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from score_phase1 import evaluate, sha256
from weight_archive import flatten_weights, load_weights


def mixture_moments(mu, sig):
    mu, sig = np.asarray(mu, dtype=np.float64), np.asarray(sig, dtype=np.float64)
    return mu.mean(0), np.sqrt(np.mean(sig**2, axis=0)+mu.var(0))


def atomic_npz(path, **values):
    tmp = path.with_suffix('.tmp.npz')
    np.savez(tmp, **values)
    tmp.replace(path)


def write_report(root, results, config):
    summary = {'configuration': config, 'seeds': results, 'noise_statistics': {}}
    lines = ['# Paired evaluation across shape-noise seeds', '',
             'The same maps, noise, full-covariance head and float32 inference are used for both methods. '
             'Each pSMILE score pools every retained weight sample from all four chains.', '',
             '| Seed | Split | Four-model ensemble | pSMILE | Paired difference |',
             '|---|---|---:|---:|---:|']
    for seed, result in results.items():
        for split, row in result.items():
            ens = row['deep_ensemble']['avg_score']
            post = row.get('psmile', {}).get('avg_score')
            lines.append(f'| {seed} | {split} | {ens:.6f} | '
                         +(f'{post:.6f} | {post-ens:+.6f} |' if post is not None else '— | — |'))
    for split in config['splits']+(['equal_split_average'] if len(config['splits']) == 2 else []):
        rows = [r[split] for r in results.values() if split in r]
        if not rows:
            continue
        stats = {}
        for model in ('deep_ensemble', 'psmile'):
            scores = np.array([r[model]['avg_score'] for r in rows if model in r])
            if len(scores):
                stats[model] = {'n_seeds': len(scores), 'mean': float(scores.mean()),
                                'sd_across_noise': float(scores.std(ddof=1)) if len(scores)>1 else None,
                                'min': float(scores.min()), 'max': float(scores.max())}
        delta = np.array([r['psmile']['avg_score']-r['deep_ensemble']['avg_score'] for r in rows if 'psmile' in r])
        if len(delta):
            stats['paired_difference'] = {'n_seeds': len(delta), 'mean': float(delta.mean()),
                'sd_across_noise': float(delta.std(ddof=1)) if len(delta)>1 else None,
                'min': float(delta.min()), 'max': float(delta.max())}
        summary['noise_statistics'][split] = stats
    lines += ['', 'Seed variation measures sensitivity to added shape noise on these fixed maps; '
              'it is not uncertainty over new cosmologies. Seed 0 reproduces the sampler evaluation noise. '
              'Repeated evaluation does not generate additional posterior weight samples.', '',
              'Summary statistics and individual-model scores are in `summary.json`.']
    tmp = root/'summary.tmp.json'; tmp.write_text(json.dumps(summary, indent=2)+'\n'); tmp.replace(root/'summary.json')
    (root/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--warm_dirs', nargs=4, type=Path, required=True)
    parser.add_argument('--warm_npz', type=Path, required=True)
    parser.add_argument('--sample_dir', type=Path, required=True)
    parser.add_argument('--out_dir', type=Path, required=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument('--splits', nargs='+', choices=['val', 'test'], default=['val', 'test'])
    parser.add_argument('--ensemble_only', action='store_true')
    parser.add_argument('--single_device', action='store_true', help='small login-GPU validation only')
    parser.add_argument('--max_eval_maps', type=int, default=0, help='validation only; production uses full splits')
    args = parser.parse_args()
    import jax
    import jax.numpy as jnp
    from flax_model import CosmoCNNFlax, load_params_npz
    from gaussian_head import marginal_std

    root = args.out_dir; root.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).resolve().parent
    official = json.loads((code/'phase1_scoring/source.json').read_text())
    assert sha256(code/'phase1_scoring/official_score.py') == official['sha256']
    config = json.loads((args.sample_dir/'args.json').read_text())
    assert config['covariance'] == 'full' and config['eval_chunk'] == 128
    steps = list(range(config['warmup_steps']+config['thin'], config['warmup_steps']+config['n_samples']+1, config['thin']))
    sample_paths = [] if args.ensemble_only else [args.sample_dir/f'positions_step{s}.npz' for s in steps]
    if not args.ensemble_only and not (args.sample_dir/'COMPLETE').exists():
        raise ValueError('Require a complete sampler run before posterior reevaluation')
    inputs = [args.warm_npz/f'warm_{k}.npz' for k in range(4)]+sample_paths
    hashes = {str(p): sha256(p) for p in inputs}
    run_config = {'seeds': args.seeds, 'splits': args.splits, 'max_eval_maps': args.max_eval_maps,
                  'single_device': args.single_device, 'ensemble_only': args.ensemble_only,
                  'chains': 4, 'draws_per_chain': len(sample_paths), 'dtype': 'float32',
                  'eval_chunk': 128, 'weights_sha256': hashes, 'official_source': official,
                  'noise_key_rule': 'PRNGKey(split_base + 10000*seed), fold_in(chunk_start); split_base=1000003/2000003',
                  'input_sha256': {str(p): sha256(p) for p in
                      [args.sample_dir/'args.json', args.sample_dir/'predictive.npz']+
                      [d/f for d in args.warm_dirs for f in ('norm.json', 'train_test_split.npz')]},
                  'code_sha256': {name: sha256(code/name) for name in
                      ('evaluate_saved_weights.py', 'flax_model.py', 'gaussian_head.py', 'weight_archive.py', 'score_phase1.py')}}
    identity = hashlib.sha256(json.dumps(run_config, sort_keys=True).encode()).hexdigest()
    if (root/'config.json').exists() and json.loads((root/'config.json').read_text()) != run_config:
        raise ValueError('Evaluation configuration changed; choose a new output directory')
    (root/'config.json').write_text(json.dumps(run_config, indent=2)+'\n')
    data_root = Path('/pscratch/sd/d/dkn16/fair_universe_wl/public_data')
    labels = np.load(data_root/'label_newrealization.npy')[:, :, :2].astype(np.float32)
    training_labels = labels.reshape(-1, 2).astype(float)
    split = np.load(args.warm_dirs[0]/'train_test_split.npz')
    norm = json.loads((args.warm_dirs[0]/'norm.json').read_text())
    for directory in args.warm_dirs[1:]:
        assert json.loads((directory/'norm.json').read_text()) == norm
        with np.load(directory/'train_test_split.npz') as other:
            for key in split.files:
                np.testing.assert_array_equal(split[key], other[key])
    mask = np.load(data_root/'WIDE12H_bin2_2arcmin_mask.npy').astype(np.float32)
    idx = jnp.asarray(np.flatnonzero(mask.ravel()))
    mask_d = jnp.asarray(mask)
    flat = np.load(data_root/'WIDE12H_bin2_2arcmin_kappa_newrealization.npy', mmap_mode='r')
    data, truth = {}, {}
    for name in args.splits:
        cosmos = split['train_cosmo_idx'] if name == 'val' else split['test_cosmo_idx']
        reals = split['val_realization_idx'] if name == 'val' else np.arange(labels.shape[1])
        data[name] = np.ascontiguousarray(flat[np.ix_(cosmos, reals)]).reshape(-1, flat.shape[-1])
        truth[name] = labels[np.ix_(cosmos, reals)].reshape(-1, 2)
        if args.max_eval_maps:
            data[name], truth[name] = data[name][:args.max_eval_maps], truth[name][:args.max_eval_maps]
    mean, std = jnp.asarray(norm['label_mean'], dtype=jnp.float32), jnp.asarray(norm['label_std'], dtype=jnp.float32)
    map_std = float(norm['map_std'])
    model = CosmoCNNFlax(n_params=2, full_covariance=True)
    warm = jax.tree.map(lambda *a: np.stack(a), *[load_params_npz(p) for p in inputs[:4]])
    template = {k: (v.shape, v.dtype) for k, v in flatten_weights(warm).items()}
    if not args.single_device and jax.local_device_count() < 4:
        raise ValueError('Four GPUs required for full posterior evaluation')

    def predict(params, k, key):
        batch = k.shape[0]
        full = jnp.zeros((batch, mask.size), jnp.float32).at[:, idx].set(k.astype(jnp.float32)).reshape(batch, *mask.shape)
        noise = jax.random.normal(key, full.shape)*(0.4/np.sqrt(2*30*2.0**2))*mask_d
        values = (full+noise)/map_std
        x = jnp.stack([values, jnp.broadcast_to(mask_d, values.shape)], axis=1)
        mu, chol = model.apply(params, x)
        return mu*std+mean, marginal_std(chol*std[:, None])
    compiled = jax.jit(predict) if args.single_device else jax.pmap(predict)

    def predictions(position, seed, step):
        target = root/f'predictions_seed{seed}_step{step}.npz'
        if target.exists():
            with np.load(target) as saved:
                if str(saved['identity']) != identity:
                    raise ValueError('Cached prediction source mismatch')
                return {k: saved[k] for k in saved.files if k != 'identity'}
        if args.single_device:
            device_position = jax.tree.map(jnp.asarray, position)
        else:
            device_position = jax.tree.map(lambda a: jax.device_put_sharded(list(a), jax.local_devices()[:4]), position)
        output = {}
        for name in args.splits:
            base_key = jax.random.PRNGKey((1_000_003 if name == 'val' else 2_000_003)+10000*seed)
            mus, sigs = [], []
            for start in range(0, len(data[name]), 128):
                k = jnp.asarray(data[name][start:start+128])
                key = jax.random.fold_in(base_key, start)
                if args.single_device:
                    pairs = [compiled(jax.tree.map(lambda a: a[c], device_position), k, key) for c in range(4)]
                    mu, sig = [np.stack([np.asarray(p[i]) for p in pairs]) for i in (0, 1)]
                else:
                    mu, sig = compiled(device_position, jnp.broadcast_to(k, (4,)+k.shape), jnp.broadcast_to(key, (4, 2)))
                mus.append(np.asarray(mu)); sigs.append(np.asarray(sig))
            output[name+'_mu'], output[name+'_sig'] = np.concatenate(mus, 1), np.concatenate(sigs, 1)
        atomic_npz(target, identity=identity, **output)
        return output

    results = {}
    reference = np.load(args.sample_dir/'predictive.npz')
    parity = {}
    for seed in args.seeds:
        ensemble = predictions(warm, seed, 0)
        rows, sums, second = {}, {}, {}
        for split_name in args.splits:
            y = truth[split_name].astype(float)
            mu, sig = ensemble[split_name+'_mu'], ensemble[split_name+'_sig']
            if seed == 0:
                for key in ('mu', 'sig'):
                    expected = reference[split_name+'_'+key][0, :, :len(y)]
                    actual = ensemble[split_name+'_'+key]
                    parity['ensemble_'+split_name+'_'+key] = float(np.max(np.abs(actual-expected)))
                    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=2e-4)
            rows[split_name] = {'deep_ensemble': evaluate(y, *mixture_moments(mu, sig), training_labels),
                                'individuals': [evaluate(y, m.astype(float), s.astype(float), training_labels) for m, s in zip(mu, sig)]}
            sums[split_name] = np.zeros_like(y); second[split_name] = np.zeros_like(y)
        for step, path in zip(steps, sample_paths):
            position, meta = load_weights(path)
            if meta['step'] != step or meta['chains'] != 4 or meta['covariance'] != 'full':
                raise ValueError('Sample metadata mismatch')
            if {k: (v.shape, v.dtype) for k, v in flatten_weights(position).items()} != template:
                raise ValueError('Sample parameter tree mismatch')
            pred = predictions(position, seed, step)
            for name in args.splits:
                mu, sig = pred[name+'_mu'].astype(float), pred[name+'_sig'].astype(float)
                if seed == 0:
                    record = np.flatnonzero(reference['steps'] == step).item()
                    for key in ('mu', 'sig'):
                        expected = reference[name+'_'+key][record, :, :len(truth[name])]
                        error = float(np.max(np.abs(pred[name+'_'+key]-expected)))
                        parity['posterior_'+name+'_'+key] = max(error, parity.get('posterior_'+name+'_'+key, 0))
                        np.testing.assert_allclose(pred[name+'_'+key], expected, atol=1e-5, rtol=2e-4)
                sums[name] += mu.sum(0); second[name] += (sig**2+mu**2).sum(0)
            print(f'seed={seed} step={step} reevaluated', flush=True)
        if sample_paths:
            count = 4*len(sample_paths)
            for name in args.splits:
                pooled = sums[name]/count
                sigma = np.sqrt(np.maximum(second[name]/count-pooled**2, 0))
                rows[name]['psmile'] = evaluate(truth[name].astype(float), pooled, sigma, training_labels)
        if len(args.splits) == 2:
            rows['equal_split_average'] = {
                model: {'avg_score': float(np.mean([rows[name][model]['avg_score'] for name in args.splits]))}
                for model in ('deep_ensemble', 'psmile') if model in rows[args.splits[0]]}
        results[str(seed)] = rows
        write_report(root, results, run_config)
        (root/'saved_prediction_parity.json').write_text(json.dumps(parity, indent=2)+'\n')
        print(f'seed={seed} scores '+json.dumps({k: {m: v[m]['avg_score'] for m in ('deep_ensemble', 'psmile') if m in v} for k, v in rows.items()}), flush=True)
    (root/'COMPLETE').write_text('All requested weights evaluated on all requested noise seeds.\n')


if __name__ == '__main__':
    main()
